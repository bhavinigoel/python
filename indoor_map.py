import cv2
import numpy as np

# Load the floor plan image
floor_plan_path = '/mnt/data/dic lab.png'  # Adjust the path to your file's location
floor_plan = cv2.imread(floor_plan_path, cv2.IMREAD_GRAYSCALE)

# Define regions for storeroom (block 2) and inner room
regions = {
    "block_2": (50, 50, 150, 150),   # (x1, y1, x2, y2)
    "inner_room": (250, 250, 350, 350)
}

# Initialize webcam
cap = cv2.VideoCapture(1)

# Function to process each frame and detect direction based on the input map
def process_frame_and_display_direction(frame, regions, current_position):
    # Convert frame to HSV for color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define the range for the marker color (e.g., red color)
    lower_red = np.array([0, 70, 50])
    upper_red = np.array([10, 255, 255])
    
    # Create a mask for the red color
    mask = cv2.inRange(hsv, lower_red, upper_red)
    
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get the largest contour (assumed to be the marker)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calculate the centroid of the largest contour
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            current_position = (cx, cy)
            
            # Draw the marker center on the frame
            cv2.circle(frame, current_position, 5, (0, 0, 255), -1)
            
            # Determine direction to the inner room
            target = regions["inner_room"]
            target_center = ((target[0] + target[2]) // 2, (target[1] + target[3]) // 2)
            
            # Calculate direction based on current position and target center
            direction = "Unknown"
            if current_position[0] < target_center[0]:
                direction = "Right"
            elif current_position[0] > target_center[0]:
                direction = "Left"
            if current_position[1] < target_center[1]:
                direction = "straight"
            elif current_position[1] > target_center[1]:
                direction = "back"
            
            # Display direction text on the frame
            cv2.putText(frame, f"Direction: {direction}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Marker not found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    return frame, current_position

current_position = None

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        break

    # Process the frame and display direction
    frame_with_direction, current_position = process_frame_and_display_direction(frame, regions, current_position)

    # Display the frame with direction
    cv2.imshow('Frame with Direction', frame_with_direction)

    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
