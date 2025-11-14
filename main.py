import numpy as np
import sklearn
from sklearn import datasets, model_selection, metrics
import matplotlib.pyplot as plt
from collections import Counter


class TreeNode:
    def __init__(self, data, feature_idx, feature_val, prediction_probs, information_gain) -> None:
        self.data = data
        self.feature_idx = feature_idx
        self.feature_val = feature_val
        self.prediction_probs = prediction_probs
        self.information_gain = information_gain
        self.feature_importance = self.data.shape[0] * self.information_gain
        self.left = None
        self.right = None

    def node_def(self) -> str:
        if (self.left or self.right):
            return f"УЗЕЛ | IG = {self.information_gain} | IF X[{self.feature_idx}] < {self.feature_val} THEN left O/W right"
        else:
            unique_values, value_counts = np.unique(self.data[:, -1], return_counts=True)
            output = ", ".join([f"{value}->{count}" for value, count in zip(unique_values, value_counts)])
            return f"ЛИСТ | Label Counts = {output} | Pred Probs = {self.prediction_probs}"


class DecisionTree:
    def __init__(self, max_depth=4, min_samples_leaf=1,
                 min_information_gain=0.0, numb_of_features_splitting=None,
                 amount_of_say=None) -> None:
        """
        Setting the class with hyperparameters
        max_depth: (int) максимальная глубина дерева
        min_samples_leaf: (int) минимальное количество образцов в каждом листе
        min_information_gain: (float) минимальный IG для разделения
        num_of_features_splitting: (str) это для выбора количества признаков в find_best_split,
          о нём см. ход работы дальше. Мы либо берём sqrt(признаков), либо log(признаков), либо все.
          Варианты значений такие: "sqrt", "log", None.
        """
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_information_gain = min_information_gain
        self.numb_of_features_splitting = numb_of_features_splitting

    def _entropy(self, class_probabilities: list) -> float:
        return -sum(p * np.log2(p) for p in class_probabilities if p > 0)

    def class_probabilities(self, labels: list):
        n = len(labels)
        labels_count = Counter(labels)
        return [val / n for val in labels_count.values()]

    def _data_entropy(self, labels: list) -> float:
        """
            Вычисляет энтропию набора меток.
            Вход: список меток объектов
            Выход: энтропия множества в битах
            Всего пара действий:
            1. Вычислите вероятности классов
            2. Примените функцию энтропии к распределению вероятностей
            """
        return self._entropy(self.class_probabilities(labels))

    def _partition_entropy(self, subsets: list) -> float:
        return sum([self._data_entropy(item) * len(item) / sum(len(subset) for subset in subsets) for item in subsets if
                    len(item) > 0])

    def _select_features_to_use(self, data: np.array) -> list:
        """
        Случайный выбор подмножества признаков для разделения узла.
        На входе:
            data: матрица признаков формы (n_samples, n_features)

        На выходе:
            feature_idx_to_use: список индексов признаков
            для использования при поиске разделения

        Стратегии выбора размера подмножества (попробуйте все 3).
        Это будет параметр numb_of_features_splitting.
            - Если это "sqrt": k = ⌊√d⌋ (стандарт для случайных лесов)
            - "log":  k = ⌊log₂(d)⌋ (более смелое решение)
            - None:   k = d (а этот вариант в CART по умолчанию)
          Здесь d - общее количество признаков.

        Поговаривают (обоснованно), что k = ⌊√d⌋ часто является оптимальным
        балансом между диверсификацией и сохранением информативности.
        """
        num_features = data.shape[1] - 1

        if self.numb_of_features_splitting == "sqrt":
            k = int(np.sqrt(num_features))
        elif self.numb_of_features_splitting == "log":
            k = int(np.log2(num_features)) if num_features > 0 else 0
        else:
            k = num_features

        k = max(1, k)

        if num_features == 0: return []

        feature_idx_to_use = np.random.choice(num_features, k, replace=False).tolist()
        return feature_idx_to_use

    def _find_best_split(self, data: np.array) -> tuple:
        min_part_entropy = float('inf')
        best_feature_idx = None
        best_threshold = None
        best_left_data = None
        best_right_data = None

        num_samples, num_total_features = data.shape
        if num_samples == 0: return None, None, None, None, float('inf')

        # Feature indices to consider for splitting (excluding the label column)
        features_to_consider = self._select_features_to_use(data)

        if not features_to_consider:  # No features to split on
            return None, None, None, None, float('inf')

        for feature_idx in features_to_consider:
            feature_values = data[:, feature_idx]
            # Candidate thresholds using percentiles
            # Using unique values ensures we don't try to split on the same value multiple times
            unique_values = np.unique(feature_values)
            if len(unique_values) < 2:  # No meaningful split if all values are the same
                continue

            # Consider 25th, 50th, 75th percentiles as thresholds
            candidate_thresholds = np.percentile(unique_values, [25, 50, 75])
            # Also add midpoints between unique values to ensure all possible splits are considered
            if len(unique_values) > 1:
                midpoints = (unique_values[:-1] + unique_values[1:]) / 2
                candidate_thresholds = np.unique(np.concatenate((candidate_thresholds, midpoints)))

            for threshold in candidate_thresholds:
                # Split data based on the threshold
                left_data = data[data[:, feature_idx] <= threshold]
                right_data = data[data[:, feature_idx] > threshold]

                # Check min_samples_leaf condition
                if len(left_data) < self.min_samples_leaf or len(right_data) < self.min_samples_leaf:
                    continue

                # Extract labels for entropy calculation
                left_labels = left_data[:, -1]
                right_labels = right_data[:, -1]

                # Calculate partition entropy
                current_partition_entropy = self._partition_entropy([left_labels, right_labels])

                # Update best split if current one is better
                if current_partition_entropy < min_part_entropy:
                    min_part_entropy = current_partition_entropy
                    best_feature_idx = feature_idx
                    best_threshold = threshold
                    best_left_data = left_data
                    best_right_data = right_data

        return best_left_data, best_right_data, best_feature_idx, best_threshold, min_part_entropy

    def _find_label_probs(self, data: np.array) -> np.array:
        """
        Вычисляет распределение вероятностей классов в заданном узле.

        Вход:
            data: матрица данных, где последний столбец содержит метки классов
        Выход:
            Вектор вероятностей [p1, p2, ..., pk] для каждого класса из обучающего набора

        Пошагово это:
            1. Извлечение меток из данных и преобразование к целочисленному типу
            2. Подсчет общего количества меток в узле
            3. Инициализация вектора вероятностей нулями
            4. Для каждого класса из обучающего набора:
               - Нахождение индексов меток, совпадающих с текущим классом
               - Вычисление эмпирической вероятности как отношения количества
               - Запись вероятности в соответствующий индекс вектора

        💡Вектор вероятностей имеет фиксированную длину (логично, что равную количеству классов)
          Классы, отсутствующие в узле, получают вероятность 0.0
          Сумма всех вероятностей равна 1.0 (с небольшой вычислительной погрешностью)
        """
        if data.shape[0] == 0:  # If node is empty, return zeros
            return np.zeros(len(self.labels_in_train))

        labels = data[:, -1].astype(int)  # Extract labels and convert to int
        total_samples = len(labels)

        # Initialize probability vector with zeros for all possible classes
        label_probs = np.zeros(len(self.labels_in_train))

        # Calculate counts for labels present in the current node
        unique_labels, counts = np.unique(labels, return_counts=True)

        # Fill in the probability vector
        for i, class_label in enumerate(self.labels_in_train):
            if class_label in unique_labels:
                # Find the index of the class_label in unique_labels
                idx = np.where(unique_labels == class_label)[0][0]
                label_probs[i] = counts[idx] / total_samples

        # Normalize probabilities to ensure they sum to 1.0 (handling potential floating point issues)
        sum_probs = np.sum(label_probs)
        if sum_probs > 0:
            label_probs /= sum_probs

        return label_probs

    def _create_tree(self, data: np.array, current_depth: int) -> TreeNode:
        """
        Рекурсивный алгоритм построения дерева 'в глубину'

        Вход:
            data: матрица данных текущего узла (признаки + метка в последнем столбце)
            current_depth: текущая глубина рекурсии (начинается с 0)

        Выход:
            Объект TreeNode, представляющий узел дерева (или лист)

        Условия остановки (по порядку проверки):
            1. Достигнута максимальная глубина (max_depth)
            2. Недостаточно samples в дочерних узлах (min_samples_leaf)
            3. Информационный прирост слишком мал (min_information_gain)
        """
        # 1. Проверка максимальной глубины
        if current_depth >= self.max_depth:
            return TreeNode(data, None, None, self._find_label_probs(data), 0.0)

        # 2. Поиск оптимального разделения
        original_entropy = self._data_entropy(data[:, -1])
        split_1_data, split_2_data, split_feature_idx, split_feature_val, min_part_entropy = self._find_best_split(data)

        # 3. Находим вероятности по меткам для текущего узла
        label_probabilities = self._find_label_probs(data)

        # 4. Вычисление информационного прироста
        information_gain = original_entropy - min_part_entropy

        # If no valid split was found or all labels are the same (perfect split already)
        if split_feature_idx is None or information_gain < self.min_information_gain:
            return TreeNode(data, None, None, label_probabilities, 0.0)

        # Create the current node
        node = TreeNode(data, split_feature_idx, split_feature_val, label_probabilities, information_gain)

        # 6. Критерии останова (дополнительные)
        # Гарантируем, что в листовых узлах достаточно данных для предсказаний
        if split_1_data.shape[0] < self.min_samples_leaf or split_2_data.shape[0] < self.min_samples_leaf:
            return TreeNode(data, None, None, label_probabilities, 0.0)  # Convert to leaf node

        # Ура, рекурсия!
        node.left = self._create_tree(split_1_data, current_depth + 1)
        node.right = self._create_tree(split_2_data, current_depth + 1)

        return node

    def _predict_one_sample(self, X: np.array) -> np.array:
        node = self.tree  # Начинаем с корневого узла
        # Обходим дерево, пока не достигнем листа
        while node.left is not None or node.right is not None:
            if X[node.feature_idx] <= node.feature_val:
                node = node.left  # Переходим в левое поддерево
            else:
                node = node.right  # Переходим в правое поддерево
        # Возвращаем распределение из листового узла
        return node.prediction_probs

    def predict_proba(self, X_set: np.array) -> np.array:
        pred_probs = np.apply_along_axis(self._predict_one_sample, 1, X_set)
        return pred_probs

    def predict(self, X_set: np.array) -> np.array:
        pred_probs = self.predict_proba(X_set)
        preds = np.argmax(pred_probs, axis=1)
        return preds

    def _print_recursive(self, node: TreeNode, level=0) -> None:
        if node is not None:
            self._print_recursive(node.left, level + 1)
            print('    ' * 4 * level + '-> ' + node.node_def())
            self._print_recursive(node.right, level + 1)

    def print_tree(self) -> None:
        self._print_recursive(node=self.tree)

    def _calculate_feature_importance(self, node):
        # Рекурсивно посещаем узлы дерева, рассчитывая важность признаков
        if node != None:
            self.feature_importances[node.feature_idx] += node.feature_importance
            self._calculate_feature_importance(node.left)
            self._calculate_feature_importance(node.right)




if __name__ == "__main__":
    iris = datasets.load_iris()

    X = np.array(iris.data)
    Y = np.array(iris.target)
    iris_feature_names = iris.feature_names

    X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y, test_size=0.25, random_state=0)
    print("Train:", X_train.shape)
    print(" Test:", X_test.shape)

    # Деревья, которые мы вырастили сами:
    my_tree = DecisionTree(max_depth=4, min_samples_leaf=1, min_information_gain=0)
    my_tree.train(X_train, Y_train)
    my_tree.print_tree()
    # Что на обучающей выборке?
    train_preds = my_tree.predict(X_set=X_train)
    print("TRAIN")
    print("Размер:", len(Y_train))
    print("Верно:", sum(train_preds == Y_train))
    print("Точность:", sum(train_preds == Y_train) / len(Y_train))
    # На тесте:
    test_preds = my_tree.predict(X_set=X_test)
    print("TEST")
    print("Размер:", len(Y_test))
    print("Верно:", sum(test_preds == Y_test))
    print("Точность:", sum(test_preds == Y_test) / len(Y_test))
    # Важность признаков
    plt.bar(range(len(my_tree.feature_importances)), list(my_tree.feature_importances.values()),
            tick_label=iris_feature_names)
    plt.xlabel("Признак")
    plt.xticks(rotation=90)
    plt.ylabel("Важность")
    plt.show()
