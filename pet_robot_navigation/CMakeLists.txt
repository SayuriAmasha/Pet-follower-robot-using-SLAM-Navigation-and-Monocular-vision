cmake_minimum_required(VERSION 3.8)

project(pet_robot_navigation)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY
    launch
    config
  DESTINATION
    share/${PROJECT_NAME}
)

install(
  FILES
    cartographer_room_03m.yaml
    cartographer_room_03m.pgm
  DESTINATION
    share/${PROJECT_NAME}
)

ament_package()
