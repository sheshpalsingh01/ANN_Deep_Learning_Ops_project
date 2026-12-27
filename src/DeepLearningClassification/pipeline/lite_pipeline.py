"""CPU inference using the exported, evaluated churn model."""

import json
from threading import Lock
from zipfile import ZipFile

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from ..entity.customer import parse_customer, prediction_result


class LitePredictionPipeline:
    def __init__(self, path):
        with ZipFile(path) as bundle:
            metadata = json.loads(bundle.read("metadata.json"))
            self.report = metadata["report"]
            self.numeric = metadata["numeric"]
            self.indicators = metadata["indicators"]
            self.interpreter = Interpreter(model_content=bundle.read("model.tflite"), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        self.lock = Lock()

    def predict(self, values):
        customer = parse_customer(values)
        features = [(customer[name] - mean) / scale for name, mean, scale in self.numeric]
        features.extend(customer[name] == category for name, category in self.indicators)
        inputs = np.asarray([features], dtype=np.float32)
        # LiteRT's input and output buffers are shared by requests in this worker.
        with self.lock:
            self.interpreter.set_tensor(self.input_index, inputs)
            self.interpreter.invoke()
            score = self.interpreter.get_tensor(self.output_index).item()
        return prediction_result(score, self.report)
