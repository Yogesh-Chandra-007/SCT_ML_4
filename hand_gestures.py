# Imports
import numpy as np
import cv2
import math

# Open Camera
capture = cv2.VideoCapture(0)

while capture.isOpened():
    
    # Capture frames from the camera
    ret, frame = capture.read()
    if not ret:
        break

    # Remove mirror effect (original camera view)
    frame = cv2.flip(frame, 1)
    
    # Draw rectangle for region of interest (ROI)
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 0)
    crop_image = frame[100:300, 100:300]
    
    # Apply Gaussian blur
    blur = cv2.GaussianBlur(crop_image, (3, 3), 0)
    
    # Convert BGR -> HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    
    # Improved skin color range for more robust detection
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask
    mask2 = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Morphological transformations
    kernel = np.ones((5, 5), np.uint8)
    mask2 = cv2.dilate(mask2, kernel, iterations=1)
    mask2 = cv2.erode(mask2, kernel, iterations=1)
    
    # Blur and threshold
    filtered = cv2.GaussianBlur(mask2, (3, 3), 0)
    _, thresh = cv2.threshold(filtered, 127, 255, 0)
    
    # Show threshold image
    cv2.imshow("Thresholded", thresh)

    # Find contours
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    drawing = np.zeros(crop_image.shape, np.uint8)
    
    try:
        if contours:
            # Find largest contour
            contour = max(contours, key=lambda x: cv2.contourArea(x))
            
            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(crop_image, (x, y), (x + w, y + h), (0, 0, 255), 0)
            
            # Convex hull
            hull = cv2.convexHull(contour)
            
            # Draw contours
            cv2.drawContours(drawing, [contour], -1, (0, 255, 0), 0)
            cv2.drawContours(drawing, [hull], -1, (0, 0, 255), 0)
            
            # Convexity defects
            hull_indices = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, hull_indices)
            
            count_defects = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(contour[s][0])
                    end = tuple(contour[e][0])
                    far = tuple(contour[f][0])

                    a = math.dist(start, end)
                    b = math.dist(far, start)
                    c = math.dist(end, far)
                    angle = (math.acos((b**2 + c**2 - a**2) / (2 * b * c)) * 180) / 3.14
                    
                    if angle <= 90:
                        count_defects += 1
                        cv2.circle(crop_image, far, 1, [0, 0, 255], -1)

                    cv2.line(crop_image, start, end, [0, 255, 0], 2)

            # Gesture mapping
            if count_defects == 0:
                cv2.putText(frame, "ONE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
            elif count_defects == 1:
                cv2.putText(frame, "TWO", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
            elif count_defects == 2:
                cv2.putText(frame, "THREE", (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
            elif count_defects == 3:
                cv2.putText(frame, "FOUR", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
            elif count_defects == 4:
                cv2.putText(frame, "FIVE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, 2)
    except Exception as e:
        print("Error:", e)

    # Show frames
    cv2.imshow("Gesture", frame)
    all_image = np.hstack((drawing, crop_image))
    cv2.imshow('Contours', all_image)
      
    # Quit on 'q'
    if cv2.waitKey(1) == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
