#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
	// 0 = webcam 1 = computer camera (if available)
    cv::VideoCapture webCam(0, cv::CAP_DSHOW);


    if (!webCam.isOpened()) {
        std::cerr << "Error: Could not open webcam." << std::endl;
        return -1;
    }

    // Set resolution
    webCam.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    webCam.set(cv::CAP_PROP_FRAME_HEIGHT, 720);


    // Load the Haar face cascade 
    cv::CascadeClassifier faceCascade;
    if (!faceCascade.load("C:\\opencv\\sources\\data\\haarcascades\\haarcascade_frontalface_default.xml")) {
        std::cerr << "Error: Could not load face cascade." << std::endl;
        return -1;
    }

    // Load the Haar eye cascade 
    cv::CascadeClassifier eyeCascade;
    if (!eyeCascade.load("C:\\opencv\\sources\\data\\haarcascades\\haarcascade_eye.xml")) {
        std::cerr << "Error: Could not load eye cascade." << std::endl;
        return -1;
    }

    // Load the Haar smile cascade 
    cv::CascadeClassifier smileCascade;
    if (!smileCascade.load("C:\\opencv\\sources\\data\\haarcascades\\haarcascade_smile.xml")) {
        std::cerr << "Error: Could not load smile cascade." << std::endl;
        return -1;
    }

    int frameCount = 0;
    std::vector<cv::Rect> lastFaces; // persists between frames

    
    while (true) 
    {
        
        // webcam frame
        cv::Mat webFrame;
        webCam >> webFrame;
		

        // Process webcam if frame is valid
        if (!webFrame.empty())
        {
            frameCount++;

            cv::flip(webFrame, webFrame, 1);  // 1 = horizontal flip, 0 = vertical flip, -1 = both axes
            double scale = 0.5; // 50% resolution
            
            // Resize for faster processing before detection
            cv::Mat smallFrame, smallGray;
            cv::resize(webFrame, smallFrame, cv::Size(), scale, scale, cv::INTER_LINEAR);

            // Convert to grayscale for face detection
            cv::cvtColor(smallFrame, smallGray, cv::COLOR_BGR2GRAY);
            cv::equalizeHist(smallGray, smallGray);


			if (frameCount % 3 == 0) // Only run face detection every 3 frames to improve performance
            {
                // Detect faces returns a vector of rectangles, one per detected face
                std::vector<cv::Rect> faces;
                faceCascade.detectMultiScale
                (
                    smallGray,
                    lastFaces,
                    1.1, // scaleFactor: how much the image size is reduced at each image scale
                    5,   // minNeighbors: how many neighbors each candidate rectangle should have to retain it
                    0,   // flags: not used for new cascade
                    cv::Size(30, 30) // minSize: minimum possible object size. Objects smaller than that are ignored.
                );
            }


			// Scale rectangles back up and draw a rectangle around each detected face
            for (const cv::Rect& face : lastFaces)
            {
				cv::Rect scaledFace
                (
                    static_cast<int>(face.x / scale),
                    static_cast<int>(face.y / scale),
                    static_cast<int>(face.width / scale),
                    static_cast<int>(face.height / scale)
				);
                
                cv::rectangle(webFrame, scaledFace, cv::Scalar(255, 0, 0), 2);

                // label it as Face square
				cv::putText(webFrame, "Face", cv::Point(scaledFace.x, scaledFace.y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(255, 0, 0), 2);


                // detect eyes and smile in faces
                // set the face region as the area to look for smiles and eyes
				cv::Mat faceROI = smallGray(face);

                std::vector<cv::Rect> eyes;
                eyeCascade.detectMultiScale
                (
                    faceROI,
                    eyes,
                    1.1,
                    10,
                    0,
                    cv::Size(20, 20)
                );

                
                std::vector<cv::Rect> smiles;
                smileCascade.detectMultiScale
                (
                    faceROI,
                    smiles,
                    1.3,
                    20,
                    0,
                    cv::Size(25, 25)
                );

                for (const cv::Rect& eye : eyes)
                {
                    cv::Rect scaledEye(
                        static_cast<int>((face.x + eye.x) / scale),
                        static_cast<int>((face.y + eye.y) / scale),
                        static_cast<int>(eye.width / scale),
                        static_cast<int>(eye.height / scale)
                    );

                    cv::rectangle(webFrame, scaledEye, cv::Scalar(0, 255, 0), 2);

                    // label it
                    cv::putText(webFrame, "Eye", cv::Point(scaledEye.x, scaledEye.y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 255, 0), 2);
                }

                for (const cv::Rect& smile : smiles)
                {
                    cv::Rect scaledSmile(
                        static_cast<int>((face.x + smile.x) / scale),
                        static_cast<int>((face.y + smile.y) / scale),
                        static_cast<int>(smile.width / scale),
                        static_cast<int>(smile.height / scale)
                    );

                    cv::rectangle(webFrame, scaledSmile, cv::Scalar(0, 255, 0), 2);

                    // label it
                    cv::putText(webFrame, "Smile", cv::Point(scaledSmile.x, scaledSmile.y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 255, 0), 2);
                }

            }
            cv::imshow("webcam Feed", webFrame);
        }
        if (cv::waitKey(1) == 'q') break;
    }

    webCam.release();
    cv::destroyAllWindows();
    return 0;
}
