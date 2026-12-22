import cv2
from moviepy.editor import ImageClip

# 1. Extract the first frame from your 15 MB video
video_source = "standing.mp4"
cap = cv2.VideoCapture(video_source)
success, frame = cap.read()

if success:
    # Save the extracted frame as a temporary static image
    cv2.imwrite("extracted_still.jpg", frame, [int(cv2.imwrite_JPEG_QUALITY), 90])
cap.release()

# 2. Convert the image into a highly compressed 1-second MP4 video
# Setting target resolution to 640p scales natively with YOLO anchors
clip = ImageClip("extracted_still.jpg", duration=1.0)
clip = clip.resize(height=640) 

# libx264 combined with a 1-second timeline will guarantee a tiny file size (<400 KB)
clip.write_videofile("final_static_1s.mp4", fps=24, codec="libx264", bitrate="300k")
print("Conversion complete!")