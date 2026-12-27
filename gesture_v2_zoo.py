"""Optional OpenCV Zoo adapter for comparing full-frame ONNX tracking."""

from importlib.util import module_from_spec, spec_from_file_location


def load_reference(path, name):
    # Only load from the explicitly supplied, trusted OpenCV reference folder.
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OrtNet:
    def __init__(self, net, path, provider, device):
        import onnxruntime as ort

        self.outputs = net.getUnconnectedOutLayersNames()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_mem_pattern = False
        targets = [provider] if provider == "CPUExecutionProvider" else [
            (provider, {"device_id": device}), "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), options, providers=targets)
        if provider not in self.session.get_providers():
            raise RuntimeError(f"{provider} did not initialize")
        self.input_name = self.session.get_inputs()[0].name

    def getUnconnectedOutLayersNames(self):
        return self.outputs

    def setInput(self, tensor):
        self.tensor = tensor

    def forward(self, names):
        return self.session.run(list(names), {self.input_name: self.tensor})


class ZooTracker:
    def __init__(self, directory, provider, device):
        import cv2

        palm = load_reference(directory / "mp_palmdet.py", "gesture_v2_palm_reference")
        hand = load_reference(directory / "mp_handpose.py", "gesture_v2_hand_reference")
        self.palm = palm.MPPalmDet(str(directory / "palm.onnx"), scoreThreshold=.58,
                                   backendId=cv2.dnn.DNN_BACKEND_OPENCV, targetId=cv2.dnn.DNN_TARGET_CPU)
        self.hand = hand.MPHandPose(str(directory / "hand.onnx"), confThreshold=.58,
                                    backendId=cv2.dnn.DNN_BACKEND_OPENCV, targetId=cv2.dnn.DNN_TARGET_CPU)
        if provider:
            self.palm.model = OrtNet(self.palm.model, directory / "palm.onnx", provider, device)
            self.hand.model = OrtNet(self.hand.model, directory / "hand.onnx", provider, device)

    def detect(self, image):
        import cv2

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        candidates = []
        for palm in self.palm.infer(bgr)[:2]:
            if min(palm[2]-palm[0], palm[3]-palm[1]) < 3:
                continue
            try:
                result = self.hand.infer(bgr, palm)
            except (ValueError, cv2.error):
                continue
            if result is None:
                continue
            side_score = float(result[130])
            side = "Right" if side_score >= .5 else "Left"
            image_points = (result[4:67].reshape(21, 3) / (width, height, width)).tolist()
            world = result[67:130].reshape(21, 3).tolist()
            candidates.append((side, max(side_score, 1-side_score), image_points, world))
        return candidates
