"""Готовит тестовый детектор руки из dynamic_gestures для C++ (cv::dnn).

Внутри оригинального hand_detector.onnx «зашиты» порог и NMS (операции NonZero,
NonMaxSuppression). OpenCV 4.x такие модели не грузит, OpenCV 5.0 грузит, но падает.
Скрипт вырезает только саму нейросеть: выходы
    boxes  [1, 4420, 4]  — x1, y1, x2, y2 в долях кадра (0..1)
    scores [1, 4420, 2]  — [фон, рука]
Порог и NMS делает наш C++ код (detector.output_format = "boxes_scores").

Запуск:
    pip install onnx onnxruntime opencv-python
    python tools/extract_det.py путь/к/dynamic_gestures/models/hand_detector.onnx models/hand_detector_raw.onnx
Если добавить третьим аргументом видео или GIF с рукой, скрипт сверит результат с оригиналом.
"""
import sys

import numpy as np
import onnx
import onnx.utils

src, dst = sys.argv[1], sys.argv[2]
video = sys.argv[3] if len(sys.argv) > 3 else None

BOXES = '/predictor/net/Concat_11_output_0'
SCORES = '/predictor/net/Softmax_output_0'
onnx.utils.extract_model(src, dst, ['input'], [BOXES, SCORES], check_model=False)

m = onnx.load(dst)
rename = {BOXES: 'boxes', SCORES: 'scores'}
for n in m.graph.node:
    n.output[:] = [rename.get(o, o) for o in n.output]
    n.input[:] = [rename.get(i, i) for i in n.input]
for o in m.graph.output:
    o.name = rename[o.name]


def set_shape(value_info, dims):
    t = value_info.type.tensor_type
    t.ClearField('shape')
    for d in dims:
        t.shape.dim.add().dim_value = d


# Фиксированные размеры: OpenCV 4.x без них не грузит модель.
set_shape(m.graph.input[0], [1, 3, 240, 320])
set_shape(m.graph.output[0], [1, 4420, 4])
set_shape(m.graph.output[1], [1, 4420, 2])
onnx.save(m, dst)
print('Сохранено:', dst)

if video:
    import cv2
    import onnxruntime as ort

    raw, full = ort.InferenceSession(dst), ort.InferenceSession(src)
    cap = cv2.VideoCapture(video)
    checked = matched = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        blob = cv2.dnn.blobFromImage(frame, 1 / 128.0, (320, 240), (127, 127, 127), True, False)
        boxes, _, scores = full.run(None, {'input': blob})
        if len(scores) == 0:
            continue
        b, s = raw.run(None, {'input': blob})
        i = int(s[0, :, 1].argmax())
        checked += 1
        matched += np.abs(b[0, i] - boxes[0]).max() < 1e-4
    print(f'Сверка с оригиналом: {matched} из {checked} кадров с рукой совпали')
