# OpenCV Live Detection (C++)

Real-time face, eye, and smile detection using a webcam and OpenCV Haar cascades.
Built in C++ with some performance optimizations including resolution scaling and frame skipping.

## Features
- Live webcam feed with face detection
- Eye and smile detection within detected face regions
- 0.5x resolution downscaling for detection (draws on full resolution)
- Frame skipping (detection runs every 3rd frame) for improved FPS

## Dependencies
- OpenCV 4.x
- Visual Studio 2022

## Build Instructions
1. Install OpenCV and add to your system PATH
2. Open the `.sln` file in Visual Studio
3. Build in x64 Debug or Release

## Notes
Haar cascade XML files are loaded from `C:\opencv\sources\data\haarcascades\`.
Update the paths in `main.cpp` if your OpenCV install is in a different location.