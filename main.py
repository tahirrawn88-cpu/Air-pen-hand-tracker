import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime


def main() -> None:
	# Initialize MediaPipe Hands and drawing utils
	mp_hands = mp.solutions.hands
	mp_drawing = mp.solutions.drawing_utils

	# Use default webcam (index 0)
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print("Error: Could not open webcam.")
		return

	# Air-writing state
	draw_canvas = None  # initialized after first frame
	last_point = None  # last index fingertip point while pinching
	pen_color = (0, 0, 255)
	pen_thickness = 5

	with mp_hands.Hands(
			max_num_hands=2,
			min_detection_confidence=0.7,
			min_tracking_confidence=0.7,
		) as hands:
		while True:
			ret, frame = cap.read()
			if not ret:
				break

			# Flip horizontally for a mirror-like view
			frame = cv2.flip(frame, 1)

			# Initialize canvas once we know frame size
			if draw_canvas is None:
				draw_canvas = np.zeros_like(frame)

			# Convert BGR to RGB for MediaPipe processing
			rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

			# Improve performance by marking the image as not writeable
			rgb_frame.flags.writeable = False
			result = hands.process(rgb_frame)
			rgb_frame.flags.writeable = True

			# Air-writing using thumb-index pinch on the first detected hand
			if result.multi_hand_landmarks:
				# Draw all hands for reference
				for hand_landmarks in result.multi_hand_landmarks:
					mp_drawing.draw_landmarks(
						frame,
						hand_landmarks,
						mp_hands.HAND_CONNECTIONS,
						mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=4),
						mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
					)

				# Use the first hand for drawing
				primary = result.multi_hand_landmarks[0]
				thumb_tip = primary.landmark[mp_hands.HandLandmark.THUMB_TIP]
				index_tip = primary.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

				# Pinch detection in normalized coordinates
				dist_norm = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
				is_pinch = dist_norm < 0.05  # lower threshold => stricter pinch

				# Convert index fingertip to pixel coords
				h, w = frame.shape[:2]
				cx = max(0, min(w - 1, int(index_tip.x * w)))
				cy = max(0, min(h - 1, int(index_tip.y * h)))
				current_point = (cx, cy)

				# Draw when pinching
				if is_pinch:
					if last_point is not None:
						cv2.line(draw_canvas, last_point, current_point, pen_color, pen_thickness)
					last_point = current_point
					# Visual indicator of drawing point
					cv2.circle(frame, current_point, 8, (0, 255, 255), -1)
				else:
					last_point = None

			# Compose canvas over frame
			output = cv2.addWeighted(frame, 1.0, draw_canvas, 1.0, 0)

			# UI instructions
			cv2.putText(
				output,
				"Pinch thumb+index to draw | C: clear | S: save | ESC: quit",
				(10, 30),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.6,
				(0, 255, 255),
				2,
				cv2.LINE_AA,
			)

			cv2.imshow("\u270b Real-Time Hand Detection", output)
			# Exit when ESC key is pressed
			key = cv2.waitKey(1) & 0xFF
			if key == 27:
				break
			if key in (ord('c'), ord('C')) and draw_canvas is not None:
				draw_canvas[:] = 0
			if key in (ord('s'), ord('S')):
				# Save current view with drawings
				filename = f"airwrite_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
				cv2.imwrite(filename, output)

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()


