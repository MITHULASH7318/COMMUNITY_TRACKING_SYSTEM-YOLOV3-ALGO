import cv2
import os
import datetime

def crowd():
    # ✅ Automatically create "output_data" folder inside your project folder
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "output_data")
    os.makedirs(output_dir, exist_ok=True)

    # ✅ Save output video inside that folder with timestamp
    output_path = os.path.join(output_dir, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_output.avi")

    # ✅ Use your main camera (0). Try 1 if you have multiple cameras.
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Camera not detected. Please check your webcam.")
        return

    cap.set(3, 1280)  # Width
    cap.set(4, 720)   # Height

    # Load model files (make sure these are in the same folder)
    classFile = 'coco.data'
    configPath = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
    weightsPath = 'frozen_inference_graph.pb'

    if not (os.path.exists(classFile) and os.path.exists(configPath) and os.path.exists(weightsPath)):
        print("❌ Model files not found. Please check the paths.")
        return

    with open(classFile, 'rt') as f:
        classNames = f.read().rstrip('\n').split('\n')

    net = cv2.dnn_DetectionModel(weightsPath, configPath)
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)

    # ✅ Video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (1280, 720))

    print("📹 Press SPACE to start/stop recording | Press Q to quit")

    recording = False

    while True:
        success, img = cap.read()
        if not success:
            print("⚠️ Failed to capture video frame.")
            break

        classIds, confs, bbox = net.detect(img, confThreshold=0.5)
        person_count = 0

        if len(classIds) != 0:
            for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
                if classId - 1 == 0:  # Detect 'person' only
                    person_count += 1
                    cv2.rectangle(img, box, color=(0, 255, 0), thickness=2)
                    cv2.putText(img, f'Person: {confidence:.2f}', (box[0], box[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(img, f'Total Persons: {person_count}', (20, 50),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)

        # Record if recording is enabled
        if recording:
            out.write(img)

        cv2.imshow("Crowd Monitor", img)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE = toggle recording
            recording = not recording
            print("🎥 Recording:", recording)
        elif key == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"✅ Video saved successfully at: {output_path}")
