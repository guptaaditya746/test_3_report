"""Implementation after Delaney et al . https://github.com/e-delaney/Instance-Based_CFE_TSC"""

from cProfile import label
from itertools import count
from operator import sub
from tslearn.neighbors import KNeighborsTimeSeries
from torchcam.methods import SmoothGradCAMpp, GradCAM
from tf_explain.core.grad_cam import GradCAM
from tf_explain.core.vanilla_gradients import VanillaGradients
from torchcam.methods import CAM
import numpy as np
from pathlib import Path
import platform
import os
import pandas as pd
import numpy as np
import numpy as np
import pickle
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import tensorflow as tf
from tslearn.barycenters import dtw_barycenter_averaging
from typing import Tuple


class NativeGuideCF:
    """
    NUN_CF according to [1] for both torch and tensorflow.
    [1] Delaney, E., Greene, D., Keane, M.T.: Instance-Based Counterfactual Explanations
        for Time Series Classification. In: Sanchez-Ruiz, A.A., Floyd, M.W. (eds.) Case-
        Based Reasoning Research and Development, vol. 12877, pp. 32–47. Springer
        International Publishing, Cham (2021), series Title: Lecture Notes in Computer
        Science.
    """

    def __init__(self, model, shape, reference_set) -> None:
        """
        In this case differentiation between time & feat not necessary as implicitly given by CNN. Only works for CNNs due to the attribution methods.
        Arguments:
            model: classification model to explain
            shape Tuple: input shape
            reference set Tuple: reference set as tuple (x,y)
            backend str: 'PYT' or  'TF'
            mode str: model either 'time' or 'feat'
        """
        self.model = model
        test_x, test_y = reference_set
        test_x = np.array(test_x, dtype=np.float32)
        # For 3D data (N, T, C), ts_length should be T. For 2D (N, F), it's F.
        if test_x.ndim == 3:
            self.ts_length = test_x.shape[1]  # Timesteps
        else:
            self.ts_length = test_x.shape[-1]  # Features

        # The model is now a ProbaModelAdapter, not a raw torch/tf model.
        # The CAM logic is PyTorch specific and will not work with generic wrappers.
        # We will bypass it for now as it's only used for one of the sub-methods.
        self.backend = "PYT" if hasattr(self.model, "parameters") else "unknown"
        if self.backend == "PYT":
            try:
                self.cam_extractor = CAM(self.model, input_shape=(shape[1], shape[2]))
            except Exception:
                print("GradCam Hook already registered")

        self.predict = self._predict_proba
        y_pred = np.argmax(self.predict(test_x), axis=1)
        self.reference_set = (test_x, y_pred)
        # Manipulate reference set replace original y with predicted y

    def _native_guide_retrieval(self, query, predicted_label, distance, n_neighbors):
        """
        This gets the nearest unlike neighbors.
        Arguments:
            query (np.array): The instance to explain.
            predicted_label (np.array): Label of instance.
            reference_set (np.array): Set of addtional labeled data (could be training or test set)
            distance (str):
            num_neighbors (int):number nearest neighbors to return
        Returns:
            [np.array]: Returns K_Nearest_Neighbors of input query with different classification label.

        """
        if type(predicted_label) != int:
            predicted_label = np.argmax(predicted_label)

        x_train, y = self.reference_set
        if len(y.shape) == 2:
            y = np.argmax(y, axis=1)

        # tslearn expects (n_samples, n_timestamps, n_features)
        # Our canonical layout is (N, T, C) for 3D and (N, F) for 2D.
        # For 2D, we reshape to (N, F, 1) to fit the tslearn API.
        X_train_nun = (
            x_train
            if x_train.ndim == 3
            else x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
        )
        query_nun = query if query.ndim == 2 else query.reshape(query.shape[0], 1)
        knn = KNeighborsTimeSeries(n_neighbors=n_neighbors, metric=distance)
        knn.fit(X_train_nun[list(np.where(y != predicted_label))])
        dist, ind = knn.kneighbors(
            query_nun.reshape(1, *query_nun.shape), return_distance=True
        )

        return dist[0], X_train_nun[np.where(y != predicted_label)][ind[0]]

    def _native_guide_wrapper(self, query, predicted_label, distance, n_neighbors):
        _, nun = self._native_guide_retrieval(
            query, predicted_label, distance, n_neighbors
        )
        out = self.predict(nun)
        return nun, np.argmax(out)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Uses the model adapter's predict_proba method.
        The adapter handles layout and returns (N, 2) probabilities.
        """
        return self.model.predict_proba(X)

    def _findSubarray(
        self, a, k
    ):  # used to find the maximum contigious subarray of length k in the explanation weight vector

        n = len(a)

        vec = []

        # Iterate to find all the sub-arrays
        for i in range(n - k + 1):
            temp = []

            # Store the sub-array elements in the array
            for j in range(i, i + k):
                temp.append(a[j])

            # Push the vector in the container
            vec.append(temp)

        sum_arr = []
        for v in vec:
            sum_arr.append(np.sum(v))

        return vec[np.argmax(sum_arr)]

    def _counterfactual_generator_swap(
        self, instance, label, subarray_length=1, max_iter=500
    ):
        # print(label)
        _, nun = self._native_guide_retrieval(instance, label, "euclidean", 1)
        if np.count_nonzero(nun.reshape(-1) - instance.reshape(-1)) == 0:
            print("Starting and nun are Identical !")

        test_x, test_y = self.reference_set
        train_x = test_x
        out = self.predict(nun)
        # print('out', out)
        if self.backend != "PYT":
            raise NotImplementedError(
                "The 'NUN_CF' method with 'swap' currently requires a PyTorch model for CAM attribution."
            )
        if self.backend == "PYT":
            training_weights = (
                self.cam_extractor(out.squeeze(0).argmax().item(), out)[0]
                .detach()
                .numpy()
            )
        elif self.backend == "TF":
            data = (instance.reshape(1, -1, 1), None)
            training_weights = self.cam_extractor.explain(
                data, self.model, class_index=label[0]
            )  # grad_cam(self.model, instance.reshape(1,-1,1))#self.cam_extractor.explain(data, self.model,class_index=label)#instance
        # Classify Original
        out = self.predict(instance)

        # individual = np.array(nun.tolist(), dtype=np.float64)
        # out=self.predict(individual)
        # print('original', out)

        most_influencial_array = self._findSubarray((training_weights), subarray_length)

        starting_point = np.where(training_weights == most_influencial_array[0])[0][0]

        X_example = instance.copy().reshape(1, -1)

        nun = nun.reshape(1, -1)
        # print('X_bef',X_example[0,starting_point:subarray_length+starting_point])
        X_example[0, starting_point : subarray_length + starting_point] = nun[
            0, starting_point : subarray_length + starting_point
        ]
        # print('X_aft',X_example[0,starting_point:subarray_length+starting_point])
        out = self.predict(X_example.reshape(-1, 1, train_x.shape[-1]))
        target = np.argsort(out)[0][-2:-1][0]
        if target == label:
            target = np.argsort(out)[0][-2:-1][1]
        # print('Target', target)
        prob_target = out[0][
            target
        ]  # torch.nn.functional.softmax(model(torch.from_numpy(test_x))).detach().numpy()[0][y_pred[instance]]
        counter = 0
        while prob_target < 0.5 and counter < max_iter:

            subarray_length += 1
            most_influencial_array = self._findSubarray(
                (training_weights), subarray_length
            )
            starting_point = np.where(training_weights == most_influencial_array[0])[0][
                0
            ]
            X_example = instance.copy().reshape(1, -1)
            # print('X_bef1', X_example[:,starting_point:subarray_length+starting_point])
            X_example[0, starting_point : subarray_length + starting_point] = nun[
                0, starting_point : subarray_length + starting_point
            ]
            # print('X_aft1', X_example[:,starting_point:subarray_length+starting_point])
            out = self.predict(X_example.reshape(-1, 1, train_x.shape[-1]))
            prob_target = out[0][target]
            counter = counter + 1
            if counter == max_iter or subarray_length == self.ts_length:
                print("Generator Swap: No Counterfactual found")
                return None, None

        return X_example, np.argmax(out, axis=1)[0]

    def _instance_based_cf(
        self, query, label, target=None, distance="dtw", max_iter=500
    ):

        d, nan = self._native_guide_retrieval(query, label, distance, 1)
        beta = 0
        insample_cf = nan.reshape(1, 1, -1)
        output = self.predict(query)

        pred_treshold = 0.5

        target = np.argsort(output)[0][-2:-1][0]
        print("Target", target)
        if target == label:
            target = np.argsort(output)[0][-2:-1][1]
        print("query", self.predict(insample_cf))
        query = query.reshape(-1)
        insample_cf = insample_cf.reshape(-1)
        generated_cf = dtw_barycenter_averaging(
            [query, insample_cf], weights=np.array([(1 - beta), beta])
        )
        generated_cf = generated_cf.reshape(1, 1, -1)
        prob_target = self.predict(generated_cf)[0][target]
        counter = 0
        print(prob_target)
        while prob_target < pred_treshold and counter < max_iter:
            beta += 0.01
            # print('ß', beta)
            generated_cf = dtw_barycenter_averaging(
                [query, insample_cf], weights=np.array([(1 - beta), beta])
            )
            generated_cf = generated_cf.reshape(1, 1, -1)
            prob_target = self.predict(generated_cf)[0][target]
            # print('are items identical',np.count_nonzero(generated_cf.reshape(-1)-query.reshape(-1)))
            # print(prob_target)

            counter = counter + 1
        if counter == max_iter:
            print("Instance-Based: No Counterfactual found")
            return None, None
        out = self.predict(generated_cf)

        return generated_cf, np.argmax(out, axis=1)[0]

    def explain(
        self,
        x: np.ndarray,
        y: int,
        method="NUN_CF",
        distance_measure="dtw",
        n_neighbors=1,
        max_iter=500,
    ) -> Tuple[np.array, int]:
        """'
        Explains a specific instance x.
        Arguments:
            x np.array : instance to be explained.
            y int: predicted label for instance x.
            method str: 'Nun_CF', 'dtw_bary_center' or 'native_guide'.
            distance_measure str: sklearn appreviation for distance of knn.
            n_neighbore int: # neighbors to select from.
            max_iter int : max number of runs
        Returns:
            Tuple: (counterfactual, counterfactual label)

        """
        if method == "NG":
            return self._native_guide_wrapper(x, y, distance_measure, n_neighbors)
        elif method == "dtw_bary_center":  # Pass max_iter to the internal function
            return self._instance_based_cf(x, y, distance_measure, max_iter=max_iter)
        elif method == "NUN_CF":
            distance_measure = "euclidean"  # Pass max_iter to the internal function
            return self._counterfactual_generator_swap(x, y, max_iter=max_iter)
        else:
            print("Unknown Method selected.")


def generate_cf(
    model,
    x: np.ndarray,
    Xtr: np.ndarray,
    method: str = "NUN_CF",
    distance_measure: str = "dtw",
    max_iters: int = 500,
    **kwargs,
) -> Tuple[np.ndarray | None, list]:
    """
    Wrapper for the NativeGuideCF explainer class.

    Args:
        model: The wrapped model (ProbaModelAdapter).
        x: The instance to explain.
        Xtr: The training data (used as reference set).
        method: The NUN_CF method to use.
        distance_measure: The distance measure for neighbor retrieval.
        max_iters: Maximum iterations for the search.
        **kwargs: Catches unused parameters like n_neighbors.

    Returns:
        A tuple of (counterfactual_instance, history_list).
        History is a placeholder for this explainer.
    """
    # The NativeGuideCF class expects the raw unwrapped model.
    # It also expects a reference set with labels, but the adapter doesn't provide them.
    # We'll pass a dummy y_train.
    y_train_dummy = np.zeros(len(Xtr))
    reference_set = (Xtr, y_train_dummy)

    # The class expects a specific shape, let's find it from the data.
    shape = x.shape
    if x.ndim == 1:  # Tabular (F,)
        shape = (1, 1, x.shape[0])  # Fake (N, C, T) for the explainer
    elif x.ndim == 2:  # Timeseries (T, C)
        shape = (1, x.shape[1], x.shape[0])  # Fake (N, C, T)

    explainer = NativeGuideCF(model, shape=shape, reference_set=reference_set)
    y_pred_proba = model.predict_proba(x[None, ...])
    y_pred_label = np.argmax(y_pred_proba, axis=1)[0]
    x_cf, _ = explainer.explain(
        x=x,
        y=y_pred_label,
        method=method,
        distance_measure=distance_measure,
        max_iter=max_iters,
        n_neighbors=kwargs.get("n_neighbors", 1),
    )
    if x_cf is None:
        raise RuntimeError("NUN-CF failed to generate a counterfactual.")
    history = [{"stage": "start"}, {"stage": "end"}]
    return x_cf.squeeze(), history
