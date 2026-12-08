#include <droan_gl/gl_interface.hpp>
#include <EGL/eglext.h>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits.h>
#include <unistd.h>

namespace {
std::string planner_gpu_pci;

[[noreturn]] void planner_gpu_fault(rclcpp::Node *node, const std::string &detail)
{
  const char *requested = std::getenv("RAVEN_PLANNER_GPU_PCI");
  std::ostringstream message;
  message << "PLANNER_GPU_FAULT pid=" << getpid()
          << " requested_pci=" << (requested ? requested : "unset")
          << " actual_pci=" << (planner_gpu_pci.empty() ? "unbound" : planner_gpu_pci)
          << " " << detail;
  RCLCPP_FATAL(node->get_logger(), "%s", message.str().c_str());
  // Stop this process: a reset or corrupt readback cannot produce fresh paths.
  throw std::runtime_error(message.str());
}

std::string canonical_pci(const std::string &value)
{
  unsigned domain, bus, device, function;
  int consumed = 0;
  if (std::sscanf(value.c_str(), "%x:%x:%x.%x%n", &domain, &bus, &device,
                  &function, &consumed) != 4 || consumed != static_cast<int>(value.size()) ||
      domain > 0xffff || bus > 0xff || device > 0x1f || function > 7)
    return {};
  char result[32];
  std::snprintf(result, sizeof(result), "%04x:%02x:%02x.%x", domain, bus, device, function);
  return result;
}

std::string render_node_pci(const char *render_node)
{
  if (!render_node)
    return {};
  const std::string path(render_node);
  const std::string name = path.substr(path.find_last_of('/') + 1);
  if (name.compare(0, 7, "renderD") != 0)
    return {};
  char resolved[PATH_MAX];
  if (!realpath(("/sys/class/drm/" + name + "/device").c_str(), resolved))
    return {};
  const std::string device(resolved);
  return canonical_pci(device.substr(device.find_last_of('/') + 1));
}

void require_gpu_ok(rclcpp::Node *node, const char *stage, bool operation_ok = true)
{
  if (!glGetGraphicsResetStatus)
    planner_gpu_fault(node, std::string("stage=") + stage + " reset_status_unavailable");
  const GLenum reset = glGetGraphicsResetStatus();
  const GLenum error = glGetError();
  if (!operation_ok || reset != GL_NO_ERROR || error != GL_NO_ERROR) {
    std::ostringstream detail;
    detail << "stage=" << stage << " operation_ok=" << operation_ok
           << " reset_status=0x" << std::hex << reset << " GL_error=0x" << error;
    planner_gpu_fault(node, detail.str());
  }
}
}  // namespace

/**
 * @brief Constructor for GLInterface
 * @param node Pointer to the ROS node for parameter access and logging
 * @param tf_buffer Pointer to TF buffer for coordinate transformations
 * 
 * Initializes GL interface with ROS parameters and prepares for
 * GPU-based disparity expansion and trajectory collision checking.
 */
GLInterface::GLInterface(rclcpp::Node *node, tf2_ros::Buffer *tf_buffer)
    : node(node), tf_buffer(tf_buffer)
{

  target_frame = airstack::get_param(node, "target_frame", std::string("map"));
  look_ahead_frame = airstack::get_param(node, "look_ahead_frame", std::string("look_ahead_point_stabilized"));
  graph_nodes = airstack::get_param(node, "graph_nodes", 10);
  expansion_radius = airstack::get_param(node, "expansion_radius", 2.0);
  seen_radius = airstack::get_param(node, "seen_radius", 1.0);
  dt = airstack::get_param(node, "dt", 0.2);
  ht = airstack::get_param(node, "ht", 10.0);
  downsample_scale = airstack::get_param(node, "downsample_scale", 2);
  graph_distance_threshold = airstack::get_param(node, "graph_distance_threshold", 1.);
  graph_angle_threshold = airstack::get_param(node, "graph_angle_threshold", 30.) * M_PI / 180.;

  total_layers = 2 * graph_nodes;
  scale = 1000000.0;
  current_node = -1;
  fx = -1.;
  look_ahead_valid = false;
}

GLInterface::~GLInterface()
{
  if (egl_display_ != EGL_NO_DISPLAY)
  {
    eglMakeCurrent(egl_display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(egl_display_, egl_context_);
    eglDestroySurface(egl_display_, egl_surface_);
    eglTerminate(egl_display_);
  }
  if (window_)
    glfwDestroyWindow(window_);
}

/**
 * @brief Process camera intrinsics and initialize OpenGL context
 * @param msg Camera info message with intrinsic parameters
 * 
 * Extracts camera intrinsics (focal length, principal point, baseline)
 * and initializes the OpenGL context for GPU processing. Only processes
 * the first message received.
 */
void GLInterface::handle_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
{
  if (fx > 0.f)
    return;

  fx = static_cast<float>(msg->k[0]) / downsample_scale;
  fy = static_cast<float>(msg->k[4]) / downsample_scale;
  cx = static_cast<float>(msg->k[2]) / downsample_scale;
  cy = static_cast<float>(msg->k[5]) / downsample_scale;
  image_width = msg->width / downsample_scale;
  image_height = msg->height / downsample_scale;
  baseline = (msg->p[3] / -msg->p[0]); // assuming right camera
  RCLCPP_INFO_THROTTLE(node->get_logger(), *(node->get_clock()), 5000,
                       "Camera intrinsics loaded: fx=%.2f fy=%.2f cx=%.2f, cy=%.2f, baseline=%.3f",
                       fx, fy, cx, cy, baseline);

  initGL(msg->width, msg->height, image_width, image_height);
}

/**
 * @brief Process disparity image and perform GPU-based obstacle expansion
 * @param msg Disparity image message from stereo camera
 * 
 * Performs the following GPU operations:
 * 1. Updates graph node with current camera pose
 * 2. Uploads disparity image to GPU texture
 * 3. Executes horizontal and vertical expansion passes
 * 4. Generates foreground (close obstacles) and background (far obstacles) layers
 * 
 * Graph nodes are added based on distance/angle thresholds to maintain
 * recent obstacle history for robust collision checking.
 */
void GLInterface::handle_disparity(const stereo_msgs::msg::DisparityImage::SharedPtr msg)
{
  if (!gl_inited)
    return;
  require_gpu_ok(node, "before_disparity_expansion");
  static std::vector<float> times;
  int times_limit = 10;

  // udpate graph
  GraphNode graph_node;
  try
  {
    geometry_msgs::msg::TransformStamped t;
    t = tf_buffer->lookupTransform(target_frame, msg->header.frame_id,
                                   rclcpp::Time(msg->header.stamp), rclcpp::Duration::from_seconds(0.1));
    tf2::fromMsg(t, graph_node.tf);
  }
  catch (tf2::TransformException &ex)
  {
    RCLCPP_ERROR_STREAM(node->get_logger(), "Transform exception in render_spheres: " << ex.what());
    return;
  }

  if ((graph.size() < 2) ||
      ((graph_node.tf.getOrigin().distance(graph[1].tf.getOrigin()) > graph_distance_threshold) || (tf2::angleShortestPath(graph_node.tf.getRotation(), graph[1].tf.getRotation()) > graph_angle_threshold)))
  {
    current_node = (current_node + 1) % graph_nodes;

    if (graph.size() < graph_nodes)
    {
      graph_node.fg_index = graph.size() * 2;
      graph_node.bg_index = graph.size() * 2 + 1;
      graph.push_front(graph_node);
    }
    else
    {
      graph_node.fg_index = graph.back().fg_index;
      graph_node.bg_index = graph.back().bg_index;
      graph.pop_back();
      graph.push_front(graph_node);
    }
  }
  else
  {
    graph_node.fg_index = graph.front().fg_index;
    graph_node.bg_index = graph.front().bg_index;
    graph.front().tf = graph_node.tf;
  }
  // upload disparity
  cv::Mat disp;
  if (msg->image.encoding == "32FC1")
    disp = cv::Mat(msg->image.height, msg->image.width, CV_32FC1, &msg->image.data[0], msg->image.step);
  else
    disp = cv_bridge::toCvCopy(msg->image, "32FC1")->image;
  // disp = 0.f;
  // disp.at<float>((int)(disp.rows/2), (int)(disp.cols/2)) = 2.f;
  glBindTexture(GL_TEXTURE_2D, texIn);
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, disp.cols, disp.rows, GL_RED, GL_FLOAT, disp.ptr<float>());
  glBindTexture(GL_TEXTURE_2D, 0);

  // clear images
  GLint zero_int = 0;
  GLint max_int = std::numeric_limits<int>::max();
  glClearTexImage(fgHoriz, 0, GL_RED_INTEGER, GL_INT, &zero_int);
  glClearTexSubImage(fgFinal, 0, 0, 0, 2 * current_node, image_width, image_height, 1, GL_RED_INTEGER, GL_INT, &zero_int);
  glClearTexSubImage(fgFinal, 0, 0, 0, 2 * current_node + 1, image_width, image_height, 1, GL_RED_INTEGER, GL_INT, &max_int);

  int work_group_size_x = 16;
  int work_group_size_y = 16;

  glBindImageTexture(0, fgHoriz, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32I);
  glBindImageTexture(1, fgFinal, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32I);
  glBindImageTexture(2, texIn, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);

  // foreground
  // horizontal pass
  glUseProgram(horizProg_);
  glUniform1i(glGetUniformLocation(horizProg_, "layer"), 2 * current_node);
  glUniform1i(glGetUniformLocation(horizProg_, "is_fg"), true);
  gl_tic();
  glDispatchCompute((image_width + work_group_size_x - 1) / work_group_size_x,
                    (image_height + work_group_size_y - 1) / work_group_size_y, 1);
  float fg_horizontal_elapsed = gl_toc();
  glMemoryBarrier(GL_ALL_BARRIER_BITS);

  // vertical pass
  glUseProgram(vertProg_);
  glUniform1i(glGetUniformLocation(vertProg_, "layer"), 2 * current_node);
  glUniform1i(glGetUniformLocation(vertProg_, "is_fg"), true);
  gl_tic();
  glDispatchCompute((image_width + work_group_size_x - 1) / work_group_size_x,
                    (image_height + work_group_size_y - 1) / work_group_size_y, 1);
  float fg_vertical_elapsed = gl_toc();

  // background
  glClearTexImage(fgHoriz, 0, GL_RED_INTEGER, GL_INT, &max_int);
  // horizontal pass
  glUseProgram(horizProg_);
  glUniform1i(glGetUniformLocation(horizProg_, "layer"), 2 * current_node + 1);
  glUniform1i(glGetUniformLocation(horizProg_, "is_fg"), false);
  gl_tic();
  glDispatchCompute((image_width + work_group_size_x - 1) / work_group_size_x,
                    (image_height + work_group_size_y - 1) / work_group_size_y, 1);
  float bg_horizontal_elapsed = gl_toc();
  glMemoryBarrier(GL_ALL_BARRIER_BITS);

  // vertical pass
  glUseProgram(vertProg_);
  glUniform1i(glGetUniformLocation(vertProg_, "layer"), 2 * current_node + 1);
  glUniform1i(glGetUniformLocation(vertProg_, "is_fg"), false);
  gl_tic();
  glDispatchCompute((image_width + work_group_size_x - 1) / work_group_size_x, (image_height + work_group_size_y - 1) / work_group_size_y, 1);
  float bg_vertical_elapsed = gl_toc();

  // timing
  float total_time = fg_horizontal_elapsed + fg_vertical_elapsed + bg_horizontal_elapsed + bg_vertical_elapsed;
  times.push_back(total_time);
  if (times.size() > times_limit)
    times.erase(times.begin());
  float average_time = 0;
  for (int i = 0; i < times.size(); i++)
    average_time += times[i];
  average_time /= times.size();
  static int iteration = 0;
  iteration++;
  // RCLCPP_INFO(node->get_logger(), "iteration: %d h v times: %.3f ms, %.3f ms, %.3f ms, %.3f ms, %.3f ms, %.3f ms",
  //       iteration, fg_horizontal_elapsed, fg_vertical_elapsed, bg_horizontal_elapsed, bg_vertical_elapsed, total_time, average_time);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  require_gpu_ok(node, "disparity_expansion");
}

/**
 * @brief Publish visualization of expanded disparity and graph nodes
 * @param hdr Header for timestamp and frame information
 * @param fg_pub Publisher for foreground expanded image
 * @param bg_pub Publisher for background expanded image
 * @param fg_bg_cloud_pub Publisher for 3D point cloud visualization
 * @param marker_pub Publisher for camera pose markers
 * 
 * Generates visualizations of:
 * - Expanded foreground/background disparity images
 * - 3D point cloud of expanded obstacles from all graph nodes
 * - Camera pose arrows showing graph node locations
 */
void GLInterface::publish_viz(const std_msgs::msg::Header &hdr,
                              rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr fg_pub,
                              rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr bg_pub,
                              rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fg_bg_cloud_pub,
                              rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub)
{
  if (!gl_inited)
    return;
  pcl::PointCloud<pcl::PointXYZI> fg_bg_cloud;

  std::vector<float> data(image_width * image_height * total_layers);
  glBindTexture(GL_TEXTURE_2D_ARRAY, fgFinal);
  glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RED_INTEGER, GL_INT, data.data());
  require_gpu_ok(node, "disparity_visualization_readback");

  for (int i = 0; i < graph.size(); i++)
  {
    const GraphNode &graph_node = graph[i];
    cv::Mat image(image_height, image_width, CV_32S, data.data() + graph_node.fg_index * image_width * image_height);

    if (i == current_node)
    {
      cv::Mat image_f;
      image.convertTo(image_f, CV_32F, 1. / scale);
      auto fg_msg = cv_bridge::CvImage(hdr, "32FC1", image_f).toImageMsg();
      fg_pub->publish(*fg_msg);
    }

    pcl::PointXYZI p;
    for (int y = 0; y < image.rows; y++)
    {
      for (int x = 0; x < image.cols; x++)
      {
        float disp = ((float)image.at<int>(y, x)) / scale;
        float depth = baseline * fx / disp;
        tf2::Vector3 v((x - cx) * depth / fx, (y - cy) * depth / fy, depth);
        tf2::Vector3 v_world = graph_node.tf * v;
        p.x = v_world.x();
        p.y = v_world.y();
        p.z = v_world.z();
        p.intensity = graph_node.fg_index;

        if (disp > 0.f && std::isfinite(disp))
          fg_bg_cloud.points.push_back(p);
      }
    }

    image = cv::Mat(image_height, image_width, CV_32S, data.data() + graph_node.bg_index * image_width * image_height);

    if (i == current_node)
    {
      cv::Mat image_f;
      image.convertTo(image_f, CV_32F, 1. / scale);
      auto bg_msg = cv_bridge::CvImage(hdr, "32FC1", image_f).toImageMsg();
      bg_pub->publish(*bg_msg);
    }

    for (int y = 0; y < image.rows; y++)
    {
      for (int x = 0; x < image.cols; x++)
      {
        float disp = ((float)image.at<int>(y, x)) / scale;
        float depth = baseline * fx / disp;
        tf2::Vector3 v((x - cx) * depth / fx, (y - cy) * depth / fy, depth);
        tf2::Vector3 v_world = graph_node.tf * v;
        p.x = v_world.x();
        p.y = v_world.y();
        p.z = v_world.z();
        p.intensity = 3 * graph_nodes + graph_node.bg_index;

        if (disp > 0.f && std::isfinite(disp))
          fg_bg_cloud.points.push_back(p);
      }
    }
  }

  graph_markers.overwrite();
  for (int i = 0; i < graph.size(); i++)
  {
    GraphNode &graph_node = graph[i];
    geometry_msgs::msg::Pose pose;
    pose.position.x = graph_node.tf.getOrigin().x();
    pose.position.y = graph_node.tf.getOrigin().y();
    pose.position.z = graph_node.tf.getOrigin().z();
    tf2::Quaternion rot;
    rot.setRPY(0, -M_PI_2, 0);
    tf2::Quaternion q = graph_node.tf.getRotation() * rot;
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();
    vis::Marker &arrow = graph_markers.add_arrow(target_frame, hdr.stamp, pose);
    arrow.set_color(0., 1., 0.);
  }
  marker_pub->publish(graph_markers.get_marker_array());

  sensor_msgs::msg::PointCloud2 output;
  pcl::toROSMsg(fg_bg_cloud, output);
  output.header = hdr;
  output.header.frame_id = target_frame;
  fg_bg_cloud_pub->publish(output);
}

/**
 * @brief Generate and evaluate trajectories using GPU
 * @param look_ahead Odometry of the look-ahead planning point
 * @param trajectory_points Output vector of trajectory points with collision info
 * @param look_ahead_to_target_tf Output transform from look-ahead frame to target frame
 * 
 * Executes GPU-based trajectory generation and collision checking:
 * 1. Transforms look-ahead position to target frame
 * 2. Generates trajectory library using snap dynamics (GPU compute shader)
 * 3. Checks all trajectories against all graph nodes for collisions (GPU)
 * 4. Returns trajectory points with collision status for each graph node
 * 
 * Trajectory points contain position, velocity, and counts of seen/unseen/collision nodes.
 */
bool GLInterface::evaluate_trajectories(const airstack_msgs::msg::Odometry &look_ahead, std::vector<TrajectoryPoint> &trajectory_points, tf2::Transform &look_ahead_to_target_tf)
{
  trajectory_points.clear();
  look_ahead_to_target_tf.setIdentity();
  if (!gl_inited)
  {
    RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                        "Trajectory evaluation skipped: OpenGL not initialized");
    return false;
  }

  airstack_msgs::msg::Odometry look_ahead_odom;
  tf2::Stamped<tf2::Transform> look_ahead_tf;
  const char *tf_stage = "look-ahead odometry";
  try
  {
    look_ahead_odom = tflib::transform_odometry(
        tf_buffer, look_ahead, look_ahead_frame, look_ahead_frame);
    tf_stage = "look-ahead to target";
    geometry_msgs::msg::TransformStamped t;
    t = tf_buffer->lookupTransform(target_frame, look_ahead_frame,
                                   look_ahead_odom.header.stamp, rclcpp::Duration::from_seconds(0.1));
    tf2::fromMsg(t, look_ahead_tf);
  }
  catch (const tf2::TransformException &ex)
  {
    RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
        "Trajectory evaluation TF failed at %s: stamp=%.9f input=%s child=%s look_ahead=%s target=%s: %s",
        tf_stage, rclcpp::Time(look_ahead.header.stamp).seconds(),
        look_ahead.header.frame_id.c_str(), look_ahead.child_frame_id.c_str(),
        look_ahead_frame.c_str(), target_frame.c_str(), ex.what());
    return false;
  }

  auto gpu_ok = [&](const char *stage, bool operation_ok = true) {
    require_gpu_ok(node, stage, operation_ok);
    return true;
  };

  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  if (!gpu_ok("before trajectory generation"))
    return false;

  // trajectory generation
  glUseProgram(traj_shader);

  glBindBuffer(GL_UNIFORM_BUFFER, common_ubo);
  State *ptr = (State *)glMapBufferRange(GL_UNIFORM_BUFFER, 0, sizeof(State),
                                         GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);

  if (!gpu_ok("state buffer mapping", ptr != nullptr))
  {
    if (ptr) glUnmapBuffer(GL_UNIFORM_BUFFER);
    return false;
  }
  *ptr = State(look_ahead_odom);
  if (!gpu_ok("state upload", glUnmapBuffer(GL_UNIFORM_BUFFER) == GL_TRUE))
    return false;

  glBindBufferBase(GL_UNIFORM_BUFFER, 0, common_ubo);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, params_ssbo);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, traj_ssbo);

  gl_tic();
  glDispatchCompute((traj_params.size() + 255) / 256, 1, 1);
  float traj_gen_elapsed = gl_toc();
  static int iteration = 0;
  iteration++;
  // RCLCPP_INFO_STREAM(node->get_logger(), "iteration: " << iteration << " TRAJ GEN TIMING: " << traj_gen_elapsed);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  if (!gpu_ok("trajectory generation"))
    return false;

  // Opt-in observation only: do not use these checks to accept/reject a trajectory.
  static const bool origin_diagnostics = std::getenv("RAVEN_PLANNER_DIAGNOSTICS") &&
      std::strcmp(std::getenv("RAVEN_PLANNER_DIAGNOSTICS"), "1") == 0;
  TrajectoryPoint generation_first{};
  GLenum diagnostic_read_error = GL_NO_ERROR;
  if (origin_diagnostics) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, traj_ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(generation_first), &generation_first);
    require_gpu_ok(node, "diagnostic_generation_readback");
  }

  // collision checking
  glUseProgram(collision_shader);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, traj_ssbo);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, transform_ssbo);

  // TODO do this only when one is updated, probably in the function where they get updated
  // TODO see if mapping a smaller region, ie only the updated mat4, is better
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, transform_ssbo);
  mat4 *transform_ptr = (mat4 *)glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                                 graph_nodes * sizeof(mat4),
                                                 GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
  if (!gpu_ok("transform buffer mapping", transform_ptr != nullptr))
  {
    if (transform_ptr) glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    return false;
  }
  for (int i = 0; i < std::min(graph_nodes, (int)graph.size()); i++)
    transform_ptr[graph[i].fg_index / 2] = mat4(graph[i].tf.inverse());
  if (!gpu_ok("transform upload", glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE))
    return false;

  mat4 look_ahead_mat4(look_ahead_tf);
  glUniformMatrix4fv(glGetUniformLocation(collision_shader, "state_tf"), 1, GL_FALSE, (float *)&look_ahead_mat4);
  glUniform1i(glGetUniformLocation(collision_shader, "graph_nodes"), graph.size());

  glBindImageTexture(0, fgFinal, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32I);

  gl_tic();
  glDispatchCompute((traj_params.size() * get_traj_size() + 255) / 256, 1, 1);
  float traj_collision_check_elapsed = gl_toc();
  // RCLCPP_INFO_STREAM(node->get_logger(), "TRAJ COLLISION CHECK TIMING: " << traj_collision_check_elapsed);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  if (!gpu_ok("collision checking"))
    return false;

  // trajectory visualization
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, traj_ssbo);
  TrajectoryPoint *output_data = (TrajectoryPoint *)glMapBuffer(GL_SHADER_STORAGE_BUFFER, GL_READ_ONLY);
  if (!gpu_ok("trajectory readback mapping", output_data != nullptr))
  {
    if (output_data) glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    return false;
  }
  std::vector<TrajectoryPoint> current_points(traj_params.size() * get_traj_size());
  memcpy(current_points.data(), output_data, current_points.size() * sizeof(TrajectoryPoint));
  if (!gpu_ok("trajectory readback", glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE))
    return false;

  // Validate execution only: do not replace or adjust any GPU trajectory value.
  // Every candidate has its own desired velocity; check all first points after
  // the collision shader's map transform, using the same float state and matrix.
  const State cpu_state(look_ahead_odom);
  const float step = static_cast<float>(dt);
  const float *matrix = look_ahead_mat4.data;
  for (size_t candidate = 0; candidate < traj_params.size(); ++candidate) {
    float pos[3] = {cpu_state.pos.x, cpu_state.pos.y, cpu_state.pos.z};
    float vel[3] = {cpu_state.vel.x, cpu_state.vel.y, cpu_state.vel.z};
    float acc[3] = {cpu_state.acc.x, cpu_state.acc.y, cpu_state.acc.z};
    float jerk[3] = {cpu_state.jerk.x, cpu_state.jerk.y, cpu_state.jerk.z};
    double magnitude[3];
    for (int axis = 0; axis < 3; ++axis) {
      const float desired = traj_params[candidate].vel_desired[axis];
      // Absolute forward-operation scale, including cancellation before clamp.
      const double snap_scale = 8.165 * (std::abs(vel[axis]) + std::abs(desired)) +
          8.1096 * std::abs(acc[axis]) + 4.027 * std::abs(jerk[axis]);
      const double h = std::abs(step);
      magnitude[axis] = std::abs(pos[axis]) + h * (std::abs(vel[axis]) +
          h * (std::abs(acc[axis]) + h * (std::abs(jerk[axis]) + h * snap_scale)));
      float snap = -8.165f * (vel[axis] - desired) -
                   8.1096f * acc[axis] - 4.027f * jerk[axis];
      snap = std::max(-100.f, std::min(100.f, snap));
      jerk[axis] += snap * step; acc[axis] += jerk[axis] * step;
      vel[axis] += acc[axis] * step; pos[axis] += vel[axis] * step;
    }
    const TrajectoryPoint &point = current_points[candidate * get_traj_size()];
    const float actual[3] = {point.v1.x, point.v1.y, point.v1.z};
    for (int axis = 0; axis < 3; ++axis) {
      double expected = matrix[12 + axis];
      double scale_bound = std::abs(matrix[12 + axis]);
      for (int component = 0; component < 3; ++component) {
        expected += static_cast<double>(matrix[component * 4 + axis]) * pos[component];
        scale_bound += std::abs(matrix[component * 4 + axis]) * magnitude[component];
      }
      // Float32 CPU/GPU arithmetic and FMA may round differently. 64 epsilon
      // covers the short integration + matrix operation chain, scaled by its
      // absolute terms; this is not a navigation-distance acceptance tolerance.
      const double roundoff_bound = 64. * std::numeric_limits<float>::epsilon() *
                                    std::max(1., scale_bound);
      if (!std::isfinite(actual[axis]) || !std::isfinite(expected) ||
          !std::isfinite(roundoff_bound) || std::abs(actual[axis] - expected) > roundoff_bound) {
        std::ostringstream detail;
        detail.precision(17);
        detail << "stage=trajectory_origin_consistency stamp="
               << rclcpp::Time(look_ahead.header.stamp).seconds()
               << " candidate=" << candidate << "/" << traj_params.size()
               << " axis=" << axis << " expected=" << expected << " actual=" << actual[axis]
               << " roundoff_bound=" << roundoff_bound;
        planner_gpu_fault(node, detail.str());
      }
    }
  }

  if (origin_diagnostics && !traj_params.empty() && !current_points.empty()) {
    State cpu(look_ahead_odom);
    float pos[3] = {cpu.pos.x, cpu.pos.y, cpu.pos.z};
    float vel[3] = {cpu.vel.x, cpu.vel.y, cpu.vel.z};
    float acc[3] = {cpu.acc.x, cpu.acc.y, cpu.acc.z};
    float jerk[3] = {cpu.jerk.x, cpu.jerk.y, cpu.jerk.z};
    for (int axis = 0; axis < 3; ++axis) {
      float snap = -8.165f * (vel[axis] - traj_params[0].vel_desired[axis]) -
                   8.1096f * acc[axis] - 4.027f * jerk[axis];
      snap = std::max(-100.f, std::min(100.f, snap));
      jerk[axis] += snap * dt; acc[axis] += jerk[axis] * dt;
      vel[axis] += acc[axis] * dt; pos[axis] += vel[axis] * dt;
    }
    tf2::Vector3 expected_first(pos[0], pos[1], pos[2]);
    tf2::Vector3 generated_first(generation_first.x(), generation_first.y(), generation_first.z());
    tf2::Vector3 map_first(current_points[0].x(), current_points[0].y(), current_points[0].z());
    tf2::Vector3 expected_map_first = look_ahead_tf * generated_first;
    const double generation_error = (generated_first - expected_first).length();
    const double collision_error = (map_first - expected_map_first).length();
    const bool abnormal = diagnostic_read_error != GL_NO_ERROR ||
        !std::isfinite(generation_error) || !std::isfinite(collision_error) ||
        generation_error > 1e-3 || collision_error > 1e-3;
    static double last_diagnostic_time = -1e30;
    const double diagnostic_time = node->get_clock()->now().seconds();
    if (diagnostic_time < last_diagnostic_time ||
        diagnostic_time - last_diagnostic_time >= (abnormal ? 1.0 : 5.0)) {
      last_diagnostic_time = diagnostic_time;
      std::uint64_t output_hash = UINT64_C(14695981039346656037);
      const auto *bytes = reinterpret_cast<const unsigned char *>(current_points.data());
      for (size_t i = 0; i < current_points.size() * sizeof(TrajectoryPoint); ++i)
        output_hash = (output_hash ^ bytes[i]) * UINT64_C(1099511628211);
      std::ostringstream report; report.precision(9);
      report << "PlannerOriginDiag stamp=" << rclcpp::Time(look_ahead.header.stamp).seconds()
             << " input_frame=" << look_ahead.header.frame_id << " target_frame=" << target_frame;
      auto xyz = [&](const char *label, const tf2::Vector3 &v) {
        report << " " << label << "=(" << v.x() << "," << v.y() << "," << v.z() << ")";
      };
      xyz("input_pose", tf2::Vector3(look_ahead.pose.position.x, look_ahead.pose.position.y, look_ahead.pose.position.z));
      xyz("cpu_pos", tf2::Vector3(cpu.pos.x, cpu.pos.y, cpu.pos.z));
      xyz("cpu_vel", tf2::Vector3(cpu.vel.x, cpu.vel.y, cpu.vel.z));
      xyz("cpu_acc", tf2::Vector3(cpu.acc.x, cpu.acc.y, cpu.acc.z));
      xyz("cpu_jerk", tf2::Vector3(cpu.jerk.x, cpu.jerk.y, cpu.jerk.z));
      xyz("tf_translation", look_ahead_tf.getOrigin());
      const tf2::Quaternion q = look_ahead_tf.getRotation();
      report << " tf_xyzw=(" << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << ")";
      xyz("cpu_expected_first", expected_first); xyz("gpu_generated_first", generated_first);
      xyz("expected_map_first", expected_map_first); xyz("gpu_map_first", map_first);
      report << " generation_error_m=" << generation_error << " collision_error_m=" << collision_error
             << " diagnostic_GL_error=" << diagnostic_read_error << " output_count=" << current_points.size()
             << " output_hash=" << std::hex << output_hash;
      if (abnormal) RCLCPP_WARN_STREAM(node->get_logger(), report.str());
      else RCLCPP_INFO_STREAM(node->get_logger(), report.str());
    }
  }

  trajectory_points.swap(current_points);
  look_ahead_to_target_tf = look_ahead_tf.inverse();
  return true;
}

/**
 * @brief Get the number of trajectory points per trajectory
 * @return Number of discrete points along each trajectory
 * 
 * Calculated as horizon time divided by time step.
 */
int GLInterface::get_traj_size()
{
  return ht / dt; // * 5;
}

/**
 * @brief Check for OpenGL errors and log to console
 * 
 * Utility function for debugging OpenGL operations.
 */
void GLInterface::check_gl_error()
{
  GLenum e = glGetError();
  if (e != GL_NO_ERROR)
    RCLCPP_INFO(node->get_logger(), "GL error: 0x%x", e);
  else
    RCLCPP_INFO(node->get_logger(), "GL error: ok");
}

/**
 * @brief Start GPU timing query
 * 
 * Begins timing of subsequent GPU operations using OpenGL queries.
 */
void GLInterface::gl_tic()
{
  require_gpu_ok(node, "before_timed_dispatch");
  glBeginQuery(GL_TIME_ELAPSED, elapsed_query);
}

/**
 * @brief End GPU timing query and return elapsed time
 * @return Elapsed time in milliseconds
 * 
 * Completes timing query and returns GPU execution time.
 */
float GLInterface::gl_toc()
{
  glEndQuery(GL_TIME_ELAPSED);
  require_gpu_ok(node, "before_timing_readback");
  GLuint64 elapsed_ns = 0;
  glGetQueryObjectui64v(elapsed_query, GL_QUERY_RESULT, &elapsed_ns);
  require_gpu_ok(node, "timing_readback");
  float elapsed_ms = elapsed_ns / 1e6;
  return elapsed_ms;
}

/**
 * @brief Initialize OpenGL context and GPU resources
 * @param original_width Original width of input disparity images
 * @param original_height Original height of input disparity images
 * @param downsampled_width Downsampled width for processing
 * @param downsampled_height Downsampled height for processing
 * 
 * Initializes:
 * - OpenGL context (EGL or GLFW)
 * - Trajectory library parameters (pitch/yaw combinations)
 * - Compute shaders for disparity expansion, trajectory generation, and collision checking
 * - GPU textures and buffers for disparity data and trajectories
 * - Uniform buffers for camera intrinsics and trajectory parameters
 */
void GLInterface::initGL(int original_width, int original_height, int downsampled_width, int downsampled_height)
{
  // CUDA_VISIBLE_DEVICES does not constrain EGL device enumeration. Match the
  // launcher's chosen physical PCI device through the DRM render-node mapping.
  const char *requested_env = std::getenv("RAVEN_PLANNER_GPU_PCI");
  const std::string requested_pci = canonical_pci(requested_env ? requested_env : "");
  if (requested_env && requested_pci.empty())
    planner_gpu_fault(node, "stage=EGL_binding invalid_RAVEN_PLANNER_GPU_PCI");
  if (!requested_env)
    RCLCPP_WARN(node->get_logger(), "No planner GPU PCI requested; selecting the first usable NVIDIA EGL device");
  const auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
      eglGetProcAddress("eglQueryDevicesEXT"));
  const auto query_device_string = reinterpret_cast<PFNEGLQUERYDEVICESTRINGEXTPROC>(
      eglGetProcAddress("eglQueryDeviceStringEXT"));
  const auto get_platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
      eglGetProcAddress("eglGetPlatformDisplayEXT"));
  EGLint device_count = 0;
  EGLint last_egl_error = EGL_SUCCESS;
  if (query_devices && query_device_string && get_platform_display &&
      query_devices(0, nullptr, &device_count))
  {
    std::vector<EGLDeviceEXT> devices(device_count);
    if (!query_devices(device_count, devices.data(), &device_count))
      device_count = 0;
    const EGLint config_attribs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_BLUE_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_RED_SIZE, 8,
        EGL_DEPTH_SIZE, 24,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE};
    const EGLint surface_attribs[] = {EGL_WIDTH, image_width, EGL_HEIGHT, image_height, EGL_NONE};
    const EGLint context_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
        EGL_CONTEXT_FLAGS_KHR, EGL_CONTEXT_OPENGL_ROBUST_ACCESS_BIT_KHR,
        EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_KHR, EGL_LOSE_CONTEXT_ON_RESET_KHR,
        EGL_NONE};
    for (EGLint i = 0; i < device_count; ++i)
    {
      const char *render_node = query_device_string(devices[i], EGL_DRM_RENDER_NODE_FILE_EXT);
      const std::string actual_pci = render_node_pci(render_node);
      if (requested_env && actual_pci != requested_pci)
        continue;
      EGLDisplay display = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
      if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr)) {
        last_egl_error = eglGetError();
        continue;
      }
      const char *vendor = eglQueryString(display, EGL_VENDOR);
      EGLConfig config;
      EGLint count = 0;
      if (!vendor || !std::strstr(vendor, "NVIDIA") || !eglBindAPI(EGL_OPENGL_API) ||
          !eglChooseConfig(display, config_attribs, &config, 1, &count) || count == 0)
      {
        last_egl_error = eglGetError();
        eglTerminate(display);
        continue;
      }
      EGLSurface surface = eglCreatePbufferSurface(display, config, surface_attribs);
      EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attribs);
      if (surface != EGL_NO_SURFACE && context != EGL_NO_CONTEXT &&
          eglMakeCurrent(display, surface, surface, context) &&
          gladLoadGLLoader(reinterpret_cast<GLADloadproc>(eglGetProcAddress)))
      {
        egl_display_ = display;
        egl_surface_ = surface;
        egl_context_ = context;
        planner_gpu_pci = actual_pci;
        GLint reset_strategy = GL_NO_RESET_NOTIFICATION;
        glGetIntegerv(GL_RESET_NOTIFICATION_STRATEGY, &reset_strategy);
        require_gpu_ok(node, "EGL_context_setup");
        if (reset_strategy != GL_LOSE_CONTEXT_ON_RESET)
          planner_gpu_fault(node, "stage=EGL_context_setup reset_notification_not_enabled");
        RCLCPP_INFO(node->get_logger(),
            "PLANNER_GPU_BOUND requested_pci=%s actual_pci=%s render_node=%s renderer=%s",
            requested_env ? requested_pci.c_str() : "unset",
            actual_pci.empty() ? "unknown" : actual_pci.c_str(), render_node ? render_node : "unknown",
            reinterpret_cast<const char *>(glGetString(GL_RENDERER)));
        break;
      }
      last_egl_error = eglGetError();
      eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
      if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
      eglTerminate(display);
    }
  }
  if (egl_context_ == EGL_NO_CONTEXT)
  {
    std::ostringstream detail;
    detail << "stage=EGL_binding target_unavailable_or_robust_context_failed devices="
           << device_count << " EGL_error=0x" << std::hex << last_egl_error;
    planner_gpu_fault(node, detail.str());
  }

  // for(float p = -90.f; p < 90.f + 1.f; p += 5.f){
  // for(float y = 0.f; y < 360.f; y += 5.f){
  for (float p = -30.f; p < 31.f; p += 15.f)
  {
    for (float y = 0.f; y < 360.f; y += 15.f)
    {
      float yaw = y * M_PI / 180.f;
      float pitch = p * M_PI / 180.f;

      TrajectoryParams params;
      params.vel_desired[0] = sin(yaw);
      params.vel_desired[1] = cos(yaw);
      params.vel_desired[2] = sin(pitch); // 0.f;
      params.vel_max = 2.f;

      traj_params.push_back(params);
    }
  }

  GLint maxWorkGroupCount[3];
  GLint maxWorkGroupSize[3];
  GLint maxInvocations;

  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &maxWorkGroupCount[0]);
  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 1, &maxWorkGroupCount[1]);
  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 2, &maxWorkGroupCount[2]);

  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 0, &maxWorkGroupSize[0]);
  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 1, &maxWorkGroupSize[1]);
  glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 2, &maxWorkGroupSize[2]);

  glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxInvocations);

  std::cout << "Max work group count: "
            << maxWorkGroupCount[0] << ", "
            << maxWorkGroupCount[1] << ", "
            << maxWorkGroupCount[2] << std::endl;

  std::cout << "Max work group size: "
            << maxWorkGroupSize[0] << ", "
            << maxWorkGroupSize[1] << ", "
            << maxWorkGroupSize[2] << std::endl;

  std::cout << "Max total invocations per group: "
            << maxInvocations << std::endl;

  std::cout << "Renderer:       " << glGetString(GL_RENDERER) << std::endl;
  std::cout << "Vendor:         " << glGetString(GL_VENDOR) << std::endl;
  std::cout << "OpenGL version: " << glGetString(GL_VERSION) << std::endl;
  std::cout << "GLSL version:   " << glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;

  glGenQueries(1, &elapsed_query);

  horizProg_ = createComputeShader(ament_index_cpp::get_package_share_directory("droan_gl") + "/shaders/disparity_expand_horizontal.cs");
  vertProg_ = createComputeShader(ament_index_cpp::get_package_share_directory("droan_gl") + "/shaders/disparity_expand_vertical.cs");

  glUseProgram(horizProg_);
  glUniform1f(glGetUniformLocation(horizProg_, "baseline"), baseline);
  glUniform1f(glGetUniformLocation(horizProg_, "fx"), fx);
  glUniform1f(glGetUniformLocation(horizProg_, "fy"), fy);
  glUniform1f(glGetUniformLocation(horizProg_, "cx"), cx);
  glUniform1f(glGetUniformLocation(horizProg_, "cy"), cy);
  glUniform1f(glGetUniformLocation(horizProg_, "expansion_radius"), expansion_radius);
  glUniform1f(glGetUniformLocation(horizProg_, "discontinuityThresh"), 1.0f);
  glUniform1f(glGetUniformLocation(horizProg_, "scale"), scale);
  glUniform1i(glGetUniformLocation(horizProg_, "downsample_scale"), downsample_scale);

  glUseProgram(vertProg_);
  glUniform1f(glGetUniformLocation(vertProg_, "baseline"), baseline);
  glUniform1f(glGetUniformLocation(vertProg_, "fx"), fx);
  glUniform1f(glGetUniformLocation(vertProg_, "fy"), fy);
  glUniform1f(glGetUniformLocation(vertProg_, "cx"), cx);
  glUniform1f(glGetUniformLocation(vertProg_, "cy"), cy);
  glUniform1f(glGetUniformLocation(vertProg_, "expansion_radius"), expansion_radius);
  glUniform1f(glGetUniformLocation(vertProg_, "discontinuityThresh"), 1.0f);
  glUniform1f(glGetUniformLocation(vertProg_, "scale"), scale);
  glUniform1i(glGetUniformLocation(vertProg_, "downsample_scale"), downsample_scale);

  std::string traj_comp_filename = ament_index_cpp::get_package_share_directory("droan_gl") + "/shaders/trajectory.cs";
  traj_shader = createComputeShader(traj_comp_filename);

  std::string collision_comp_filename = ament_index_cpp::get_package_share_directory("droan_gl") + "/shaders/collision.cs";
  collision_shader = createComputeShader(collision_comp_filename);

  std::string traj_collision_comp_filename = ament_index_cpp::get_package_share_directory("droan_gl") + "/shaders/traj_collision.cs";
  traj_collision_shader = createComputeShader(traj_collision_comp_filename);

  glUseProgram(collision_shader);
  glUniform1f(glGetUniformLocation(collision_shader, "fx"), fx);
  glUniform1f(glGetUniformLocation(collision_shader, "fy"), fy);
  glUniform1f(glGetUniformLocation(collision_shader, "cx"), cx);
  glUniform1f(glGetUniformLocation(collision_shader, "cy"), cy);
  glUniform1f(glGetUniformLocation(collision_shader, "baseline"), baseline);
  glUniform1i(glGetUniformLocation(collision_shader, "width"), image_width);
  glUniform1i(glGetUniformLocation(collision_shader, "height"), image_height);
  glUniform1i(glGetUniformLocation(collision_shader, "limit"), traj_params.size() * get_traj_size());
  glUniform1f(glGetUniformLocation(collision_shader, "scale"), scale);
  glUniform1f(glGetUniformLocation(collision_shader, "expansion_radius"), expansion_radius);

  RCLCPP_INFO_STREAM(node->get_logger(), "traj info: " << traj_params.size() << " " << get_traj_size() << " " << dt);
  glUseProgram(traj_shader);
  glUniform1i(glGetUniformLocation(traj_shader, "traj_count"), traj_params.size());
  glUniform1i(glGetUniformLocation(traj_shader, "traj_size"), get_traj_size());
  glUniform1f(glGetUniformLocation(traj_shader, "dt"), dt);
  glUniform1f(glGetUniformLocation(traj_shader, "seen_radius"), seen_radius);
  glUseProgram(0);

  glGenTextures(1, &texIn);
  glBindTexture(GL_TEXTURE_2D, texIn);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, original_width, original_height);

  std::vector<int> zeros(image_width * image_height, 0);
  std::vector<int> maxv(image_width * image_height, std::numeric_limits<int>::max());
  glGenTextures(1, &fgHoriz);
  glBindTexture(GL_TEXTURE_2D, fgHoriz);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32I, image_width, image_height);

  glGenTextures(1, &bgHoriz);
  glBindTexture(GL_TEXTURE_2D, bgHoriz);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32I, image_width, image_height);

  glGenTextures(1, &fgFinal);
  glBindTexture(GL_TEXTURE_2D_ARRAY, fgFinal);
  glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32I, image_width, image_height, total_layers);

  glGenTextures(1, &bgFinal);
  glBindTexture(GL_TEXTURE_2D, bgFinal);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32I, image_width, image_height);

  glGenBuffers(1, &common_ubo);
  glBindBuffer(GL_UNIFORM_BUFFER, common_ubo);
  glBufferData(GL_UNIFORM_BUFFER, sizeof(CommonInit), nullptr, GL_DYNAMIC_DRAW);

  glGenBuffers(1, &params_ssbo);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, params_ssbo);
  glBufferData(GL_SHADER_STORAGE_BUFFER, traj_params.size() * sizeof(TrajectoryParams), traj_params.data(), GL_STATIC_DRAW);

  glGenBuffers(1, &traj_ssbo);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, traj_ssbo);
  glBufferData(GL_SHADER_STORAGE_BUFFER, traj_params.size() * get_traj_size() * sizeof(TrajectoryPoint), nullptr, GL_DYNAMIC_COPY);

  glGenBuffers(1, &transform_ssbo);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, transform_ssbo);
  glBufferData(GL_SHADER_STORAGE_BUFFER, graph_nodes * sizeof(mat4), nullptr, GL_DYNAMIC_COPY);

  glGenBuffers(1, &collision_info_ubo);
  glBindBuffer(GL_UNIFORM_BUFFER, collision_info_ubo);
  glBufferData(GL_UNIFORM_BUFFER, sizeof(CollisionInfo), nullptr, GL_DYNAMIC_DRAW);

  require_gpu_ok(node, "OpenGL_resource_initialization");
  gl_inited = true;
}

/**
 * @brief Compile and link an OpenGL compute shader from file
 * @param file Path to compute shader source file
 * @return OpenGL program handle
 * 
 * Loads, compiles, and links a compute shader program. Logs any
 * compilation or linking errors.
 */
GLuint GLInterface::createComputeShader(const std::string &file)
{
  std::ifstream f(file);
  std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const char *c = src.c_str();

  RCLCPP_INFO_STREAM(node->get_logger(), file);

  GLuint s = glCreateShader(GL_COMPUTE_SHADER);
  glShaderSource(s, 1, &c, nullptr);
  glCompileShader(s);
  GLint ok;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok)
  {
    char log[1024];
    glGetShaderInfoLog(s, 1024, nullptr, log);
    RCLCPP_ERROR(node->get_logger(), "Shader compile error: %s", log);
  }
  GLuint p = glCreateProgram();
  glAttachShader(p, s);
  glLinkProgram(p);

  GLint success = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &success);
  if (!success)
  {
    GLchar info[1024];
    glGetProgramInfoLog(p, sizeof(info), NULL, info);
    std::cerr << "Link failed: " << info << std::endl;
  }

  glDeleteShader(s);
  return p;
}
