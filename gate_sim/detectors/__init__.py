"""偵測器工廠。之後接上 N6 實際部署版本時，在這裡加一個名字即可。"""


def make_detector(cfg: dict):
    name = cfg["name"]
    if name.startswith("blazeface"):
        from .blazeface import BlazeFaceDetector

        return BlazeFaceDetector(cfg)
    if name.startswith("yolov8n_face"):
        from .yolov8_face import YoloFaceDetector

        return YoloFaceDetector(cfg)
    raise ValueError(f"unknown detector {name}")
