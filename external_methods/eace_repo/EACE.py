import random
import numpy as np
import logging
from rich.logging import RichHandler
from rich.table import Table

logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)
# ADD THIS LINE:
logging.getLogger("matplotlib").setLevel(logging.WARNING)
log = logging.getLogger("rich")
import scipy.io
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
import math
from pyod.models.lof import LOF
import os
import time
from scipy.interpolate import make_interp_spline
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt


class Mysuanfa:
    def __init__(self):

        # breakpoint()
        log.info("[bold green]Initializing EACE Algorithm[/bold green]")
        # 读取 mat 文件
        mat_file = "Datasets/cover.mat"
        log.debug(f"Loading data from '{mat_file}'")
        data = scipy.io.loadmat(mat_file)

        # # 查看文件中的所有变量
        # print(data.keys())
        # 假设你的 mat 文件中有一个名为 'variable_name' 的变量
        y = data["y"]
        X = data["X"]
        log.debug(f"Loaded data with X shape: {X.shape} and y shape: {y.shape}")
        data1 = np.column_stack((X, y))

        data2 = pd.DataFrame(
            data1, columns=("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "type")
        )
        log.debug(f"Full dataset shape: {data2.shape}")
        data3 = data2[data2["type"] == 1]
        new_instance = data3.iloc[3].to_frame().T
        self.query_instance_type = new_instance
        log.info(f"Selected query instance (with type):\n{self.query_instance_type}")
        self.query_instance_notype = new_instance.drop("type", axis=1)
        log.info(
            f"Selected query instance (features only):\n{self.query_instance_notype}"
        )
        qs = data2.loc[data2["type"] == 1]
        df = data2.drop(qs.index, axis=0)
        self.data_full_feature = df
        self.no_type_df = self.data_full_feature.drop("type", axis=1)
        log.debug(
            f"Training data shape (without query's class and other instances of its class): {self.no_type_df.shape}"
        )

        # 构建一个LOF异常检测器，同时构建一个可以计算lof得分的函数
        # 一个
        log.debug("Initializing StandardScaler")
        self.scaler = StandardScaler()
        data_x = self.scaler.fit_transform(self.no_type_df)
        self.train_data = data_x
        log.debug("Training data scaled")
        self.model_lof = self.train_lof(
            self.train_data, 10, 0.1
        )  # 50表示近邻，0.05表示期待出现异常的比例

        # 一个
        log.debug("Initializing and fitting PyOD LOF model")
        self.clf = LOF(n_neighbors=10, contamination=0.1)
        self.clf.fit(self.train_data)

    def show_picture(self):
        if not os.path.exists(self.figure_save_path):
            os.makedirs(self.figure_save_path)
        filename = "方向损失" + str(time.time()) + ".png"
        self.picture.savefig(os.path.join(self.figure_save_path, filename))
        self.picture.show()

    def generate_counterfactuals(
        self,
        query_instance,
        total_CFs,
        initialization="kdtree",
        desired_range=None,
        desired_class="opposite",
        proximity_weight=0.2,
        sparsity_weight=0.2,
        diversity_weight=5.0,
        categorical_penalty=0.1,
        algorithm="DiverseCF",
        features_to_vary="all",
        permitted_range=None,
        yloss_type="hinge_loss",
        diversity_loss_type="dpp_style:inverse_dist",
        feature_weights="inverse_mad",
        stopping_threshold=0.5,
        posthoc_sparsity_param=0.1,
        posthoc_sparsity_algorithm="binary",
        maxiterations=500,
        thresh=1e-2,
        verbose=False,
    ):
        self.population_size = 10 * total_CFs
        # breakpoint()
        self.total_CFs = total_CFs
        log.info(f"Starting counterfactual generation for {total_CFs} CFs.")
        log.debug(f"Population size: {self.population_size}")

        log.debug("Predicting class for query instance")
        test_pred = self.clf.decision_function(self.biaozhunhua(query_instance))
        # score = self.clf.decision_scores_
        self.test_pred = test_pred
        self.y_test_pred = self.clf.predict(self.biaozhunhua(query_instance))
        log.info(
            f"Query instance original prediction: {self.y_test_pred[0]}, score: {self.test_pred[0]:.4f}"
        )

        desired_class = 1 - self.y_test_pred
        self.class_d = desired_class
        self.do_param_initializations()
        log.info(f"Desired class for counterfactuals: {desired_class[0]}")
        features_to_vary = self.no_type_df.columns.tolist()
        self.continuous_feature_names = self.no_type_df.columns.tolist()

        self.find_counterfactuals(
            query_instance,
            desired_range,
            desired_class,
            features_to_vary,
            # The line below was changed to have a smaller threshold to avoid premature stopping
            maxiterations=500,
            thresh=1e-7,
            verbose=False,
        )

    def paint_picture(self, query_instance, itration):
        for i in range(len(query_instance)):
            self.picture.scatter(
                query_instance[i][0], query_instance[i][1], color="purple"
            )
            self.picture.text(
                query_instance[i][0] + 0.1, query_instance[i][1] + 0.1, itration
            )
            break

    def biaozhunhua(self, queryinstance):
        # log.debug(f"Standardizing data of shape {queryinstance.shape}")
        shuju = queryinstance
        if not isinstance(queryinstance, pd.DataFrame):
            shuju = pd.DataFrame(shuju)
        shuju.columns = self.no_type_df.columns.tolist()
        shuju_plus = self.scaler.transform(shuju)
        return shuju_plus

    def do_param_initializations(self):
        self.feature_range = self.get_valid_feature_range()
        log.debug("Initialized feature ranges for mutation.")
        # log.debug(f"Feature ranges:\n{self.feature_range}")

        # self.do_loss_initializations(yloss_type, diversity_loss_type, feature_weights, encoding='label')
        # self.update_hyperparameters(proximity_weight, sparsity_weight, diversity_weight, categorical_penalty)

    def get_valid_feature_range(self):
        stats = self.no_type_df.describe()

        stats_dict = stats.to_dict()

        limits_dict = {}
        for col in self.no_type_df.columns:
            limits_dict[col] = [stats_dict[col]["min"], stats_dict[col]["max"]]

        return limits_dict

    def update_hyperparameters(
        self, proximity_weight, sparsity_weight, diversity_weight, categorical_penalty
    ):
        """Update hyperparameters of the loss function"""

        self.proximity_weight = proximity_weight
        self.sparsity_weight = sparsity_weight
        self.diversity_weight = diversity_weight
        self.categorical_penalty = categorical_penalty

    def train_lof(self, train_data, k, contamination):
        log.debug(
            f"Training custom LOF model with k={k} and contamination={contamination}"
        )
        lof = LocalOutlierFactor(
            n_neighbors=k, contamination=contamination, novelty=True
        )
        lof.fit(train_data)
        return lof

    def perturb(self, lst):
        # 获取列表的行数和列数
        rows, cols = len(lst), len(lst[0])
        # 遍历列表中的每个元素
        for i in range(rows):
            for j in range(cols):
                # 生成随机数
                rand_num = random.uniform(-1, 1)
                # 计算扰动范围
                perturb_range = lst[i][j] * 0.2
                # 计算扰动后的值
                perturbed_val = lst[i][j] + rand_num * perturb_range
                # 更新列表中的元素
                lst[i][j] = perturbed_val
        return lst

    def find_counterfactuals(
        self,
        query_instance,
        desired_range,
        desired_class,
        features_to_vary,
        maxiterations,
        thresh,
        verbose,
    ):
        """Finds counterfactuals by generating cfs through the genetic algorithm"""
        # breakpoint()
        log.info(
            "[bold blue]Starting genetic algorithm to find counterfactuals[/bold blue]"
        )
        population = []
        zhong = query_instance.values[0]
        # print(zhong)
        # print(query_instance)
        # exit()
        for i in range(10):
            # The line below was changed to use self.population_size
            population.append(list(zhong))

        population = self.perturb(population)
        iterations = 0
        previous_best_loss = -np.inf  # 代表负无穷
        current_best_loss = np.inf  # 代表正无穷

        stop_cnt = 0
        cfs_preds = [np.inf] * self.total_CFs
        to_pred = None
        # self.query_instance_normalized = self.data_interface.normalize_data(self.x1)
        # self.query_instance_normalized = self.query_instance_normalized.astype('float')
        query_instance = zhong
        self.x = []
        self.y = []
        # 绘制问询实例在初始数据集中的位置
        log.debug(
            f"Starting GA loop for max {maxiterations} iterations with stop threshold {thresh}"
        )
        while iterations < maxiterations and self.total_CFs > 0:
            log.debug(
                f"Iteration {iterations+1}/{maxiterations} | Population size: {len(population)}"
            )
            if abs(previous_best_loss - current_best_loss) <= thresh:
                stop_cnt += 1
            else:
                stop_cnt = 0
            if stop_cnt >= 20:
                break
            log.debug(
                f"Iteration {iterations+1}/{maxiterations} | Current Best Loss: {current_best_loss:.4f}"
            )
            previous_best_loss = current_best_loss  # type: ignore
            population = np.unique(tuple(map(tuple, population)), axis=0)
            population_fitness = self.compute_loss(
                population, desired_range, desired_class
            )
            population_fitness = population_fitness[population_fitness[:, 1].argsort()]

            # a = self.biaozhunhua(population)
            # population_fitness1 = self.compute_loss1(population, desired_range, desired_class)
            # # population_fitness1 = population_fitness1[population_fitness1[:, 1].argsort()]
            # current_best_loss1 = population_fitness1[0]
            # pop = self.compute_loss1(a,desired_range,desired_class)
            # k = self.clf.decision_function(a)

            # pop = np.mean(pop)
            current_best_loss = population_fitness[0][1]

            self.x.append(iterations + 1)
            self.y.append(current_best_loss)

            # to_pred = np.array([population[int(tup[0])] for tup in population_fitness[:self.total_CFs]])

            # if self.total_CFs > 0:
            #     cfs_preds = self._predict_fn_custom(to_pred, desired_class)

            # self.total_CFS of the next generation obtained from the fittest members of current generation
            top_members = self.total_CFs
            new_generation_1 = np.array(
                [population[int(tup[0])] for tup in population_fitness[:top_members]]
            )
            log.debug(
                f"Selected {len(new_generation_1)} fittest members (elites) for the next generation."
            )
            # print('最优父代')
            # print(new_generation_1)
            # self.paint_picture(new_generation_1, iterations)

            # rest of the next generation obtained from top 50% of fittest members of current generation
            rest_members = self.population_size - top_members
            new_generation_2 = None

            # 交叉生成后代
            if rest_members > 0:
                log.debug(
                    f"Generating {rest_members} new members through crossover (mating)."
                )
                new_generation_2 = np.zeros((rest_members, self.no_type_df.shape[1]))
                for new_gen_idx in range(rest_members):
                    medium = len(population_fitness) / 2
                    parent1 = population[
                        int(
                            random.choice(population_fitness[0 : math.floor(medium)])[0]
                        )
                    ]
                    parent2 = population[
                        int(
                            random.choice(population_fitness[0 : math.floor(medium)])[0]
                        )
                    ]
                    child = self.mate(
                        parent1, parent2, features_to_vary, query_instance
                    )
                    # a1 = self.compute_loss(parent1.reshape(1, 11), [], 0)[0][1]
                    # b1 = self.compute_loss(parent2.reshape(1, 11), [], 0)[0][1]
                    # c1 = self.compute_loss(child.reshape(1, 11), [], 0)[0][1]
                    # if a1 <= b1:
                    #     if a1 <= c1:
                    #         new_generation_2[new_gen_idx] = parent1
                    #     elif c1 <= b1:
                    #         new_generation_2[new_gen_idx] = child
                    #     else:
                    #         new_generation_2[new_gen_idx] = parent2
                    # else:
                    #     if b1 <= c1:
                    #         new_generation_2[new_gen_idx] = parent2
                    #     else:
                    #         new_generation_2[new_gen_idx] = child
                    new_generation_2[new_gen_idx] = child
            # print('杂交子代')
            # print(new_generation_2)
            if new_generation_2 is not None:
                if self.total_CFs > 0:
                    population = np.concatenate([new_generation_1, new_generation_2])
                    log.debug(
                        f"New population created with {len(population)} members (elites + offspring)."
                    )
                else:
                    population = new_generation_2
            else:
                raise SystemError(
                    "The number of total_Cfs is greater than the population size!"
                )

            # print('##########################')
            iterations += 1
        log.info(
            f"GA finished after {iterations} iterations. Reason: {'Max iterations reached' if iterations == maxiterations else 'Loss converged'}."
        )
        # self.show_picture()
        self.cfs_preds = []
        log.info("Finalizing and evaluating generated counterfactuals.")
        self.final_cfs = []
        i = 0
        while i < self.total_CFs:
            q = pd.DataFrame([population[i]])
            predictions = self.clf.predict(self.biaozhunhua(q))
            self.final_cfs.append(population[i])
            # checking if predictions is a float before taking the length as len() works only for array-like
            # elements. isinstance(predictions, (np.floating, float)) checks if it's any float (numpy or otherwise)
            # We do this as we take the argmax if the prediction is a vector -- like the output of a classifier
            if (
                not isinstance(predictions, (np.floating, float))
                and len(predictions) > 1
            ):
                self.cfs_preds.append(np.argmax(predictions))
            elif isinstance(predictions, np.ndarray):
                self.cfs_preds.append(predictions[0])
            else:
                self.cfs_preds.append(predictions)
            i += 1

        # converting to dataframe
        cf_instance_df = pd.DataFrame(
            self.final_cfs, columns=self.no_type_df.columns.tolist()
        )

        cf_instance_df = cf_instance_df.assign(type=self.cfs_preds)
        print(self.query_instance_type)

        log.debug("Checking if generated CFs are valid and assigning type.")
        for i in range(len(cf_instance_df)):
            if cf_instance_df.at[i, "type"] != 1:
                log.debug(f"CF {i} is a successful counterfactual.")
                cf = pd.DataFrame(cf_instance_df.iloc[i]).transpose()
                type_name = self.jurge_type(cf)
                cf_instance_df.at[i, "type"] = type_name
        log.debug("Calculating appraisal metrics for generated CFs.")

        self.distance_appraise = []
        self.lof_appraise = []
        for i in range(len(cf_instance_df)):
            # 计算原事实到簇心的距离，判断其应属于哪个类
            catilogy = self.compute_belong(self.query_instance_type)
            log.debug(f"Original query instance is closest to cluster '{catilogy}'.")
            # print(catilogy)
            # 计算反事实到上述簇心的距离，判断哪个算法好
            suppose_heart = self.heart_dictionary[catilogy]
            # print(suppose_heart)
            log.debug(
                f"Calculating distance for CF {i} to the heart of cluster '{catilogy}'."
            )
            cf = pd.DataFrame(cf_instance_df.iloc[i]).transpose()
            cf = cf.drop("type", axis=1)

            array_1 = np.array(cf.values)
            array_1 = array_1.astype(np.float32)
            array_2 = np.array(suppose_heart.values[0])
            array_2 = array_2.astype(np.float32)
            result = np.linalg.norm(array_1 - array_2, axis=1)
            self.distance_appraise.append(result[0])
            # 计算反事实所处位置的密度，比较哪个算法好
            cf_biaozhunhua = self.biaozhunhua(cf)
            test_pred = self.clf.decision_function(cf_biaozhunhua)
            self.lof_appraise.append(test_pred[0])

        # 输出一则为异常，除非是属于一类
        log.info(f"Generated Counterfactuals:\n{cf_instance_df}")
        # Create a rich Table to display the results in a structured way
        table = Table(
            title="[bold cyan]Generated Counterfactuals and Appraisal[/bold cyan]",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("CF #", style="dim", width=6)
        for col in cf_instance_df.columns:
            table.add_column(str(col))
        table.add_column("Distance", justify="right", style="green")
        table.add_column("LOF Score", justify="right", style="yellow")

        # Add rows to the table
        for i in range(len(cf_instance_df)):
            row_data = [f"CF {i+1}"]
            row_data.extend([f"{val:.4f}" for val in cf_instance_df.iloc[i].values])
            row_data.append(f"{self.distance_appraise[i]:.4f}")
            row_data.append(f"{self.lof_appraise[i]:.4f}")
            table.add_row(*row_data)

        log.info(table)
        log.info(f"[bold yellow]Final Appraisal Scores:[/bold yellow]")
        log.info(f"  - Average Distance Score: {np.mean(self.distance_appraise):.4f}")
        log.info(f"  - Average LOF Score: {np.mean(self.lof_appraise):.4f}")
        log.info(
            f"  - [green]Average Distance Score[/green]: {np.mean(self.distance_appraise):.4f}"
        )
        log.info(
            f"  - [yellow]Average LOF Score[/yellow]: {np.mean(self.lof_appraise):.4f}"
        )

    def compute_belong(self, queryinstance):
        cluster_centers = np.array(list(self.heart_dictionary.values()))
        cluster_centers = cluster_centers.reshape(cluster_centers.shape[0], -1)
        array_1 = queryinstance.drop("type", axis=1).values[0]
        array_1 = array_1.astype(np.float32)
        array_2 = cluster_centers
        array_2 = array_2.astype(np.float32)
        distances = np.linalg.norm(array_2 - array_1, axis=1)
        nearest_cluster_index = np.argmin(distances)
        log.debug(f"Distances to cluster hearts: {distances}")
        nearest_cluster_key = list(self.heart_dictionary.keys())[nearest_cluster_index]
        return nearest_cluster_key

    def jurge_type(self, cf_instance):
        type_name = []
        distance = []
        grouped = self.data_full_feature.groupby("type")
        new_dfs = [grouped.get_group(x) for x in grouped.groups]
        for new_df in new_dfs:
            heart = new_df.drop("type", axis=1).mean().to_frame().transpose()

            array_1 = np.array(cf_instance.drop("type", axis=1).values)
            array_1 = array_1.astype(np.float32)
            array_2 = np.array(heart.values[0])
            array_2 = array_2.astype(np.float32)
            cf_heart_diatance = np.linalg.norm(array_1 - array_2, axis=1)
            distance.append(cf_heart_diatance)
            df = new_df.reset_index(drop=True)
            catilogy = df.at[0, "type"]
            type_name.append(catilogy)
        arr = np.array(distance)
        # 获取均值最小的行的索引
        log.debug(
            f"Determining type for CF. Distances to cluster hearts: {arr.flatten()}"
        )
        min_index = arr.argmin()
        # 取出均值最小的一维数组
        min_arr = type_name[min_index]
        log.debug(f"CF assigned to type '{min_arr}'.")
        return min_arr

    def compute_loss(self, cfs, desired_range, desired_class):
        """Computes the overall loss"""
        # breakpoint()
        # log.debug(f"Computing loss for a population of size {len(cfs)}")

        self.lof_loss = self.computelof_loss(cfs)
        self.yloss = self.compute_yloss(cfs, desired_range, desired_class)
        self.direction_loss = self.compute_direction_loss(cfs)
        self.proximity_loss = self.compute_proximity_loss(cfs)
        self.distance_loss = self.compute_distance_loss(cfs)
        self.sp_loss = self.compute_proximity_loss(cfs)

        # Log individual loss components for a sample from the population for debugging
        if random.random() < 0.05:  # Log for 5% of calls to avoid spamming
            sample_idx = 0
            log.debug(f"Sample Loss Calculation (individual {sample_idx}):")
            log.debug(f"  - yloss: {self.yloss[sample_idx]:.4f}")
            log.debug(f"  - distance_loss: {self.distance_loss[sample_idx]:.4f}")
            # You can add other loss components here if they are part of the final calculation
            # log.debug(f"  - lof_loss: {self.lof_loss[sample_idx]:.4f}")
            # log.debug(f"  - direction_loss: {self.direction_loss[sample_idx]:.4f}")

        self.loss = np.reshape(np.array(1 * self.yloss + self.distance_loss), (-1, 1))
        # 我删除了多样性损失(self.proximity_weight * self.proximity_loss)，self.optics_loss，self.yloss，
        # self.sparsity_weight * self.sparsity_loss
        index = np.reshape(np.arange(len(cfs)), (-1, 1))
        self.loss = np.concatenate([index, self.loss], axis=1)
        return self.loss

    def compute_loss1(self, cfs, desired_range, desired_class):
        """Computes the overall loss"""

        self.lof_loss = self.computelof_loss(cfs)

        return self.lof_loss

    def compute_distance_loss(self, cfs):
        new_cfs = self.biaozhunhua(cfs)
        new_query = self.biaozhunhua(self.query_instance_notype)[0]
        distances = np.linalg.norm(new_cfs - new_query, axis=1)
        return distances

    def compute_direction_loss(self, cfs):
        direct_distance = []
        new_cfs = self.biaozhunhua(cfs)
        cluster_heart, cluster_radius = self.compute_cluster_heart_and_r()
        for i in range(len(cluster_heart)):
            cluster_heart_bianma = self.biaozhunhua(cluster_heart[i])
            c_c_distance = np.linalg.norm(new_cfs - cluster_heart_bianma[0], axis=1)

            distances = abs(c_c_distance - cluster_radius[i])
            direct_distance.append(distances)

        # 计算每一行的均值
        arr = np.array(direct_distance)
        means = arr.mean(axis=1)

        # 获取均值最小的行的索引
        min_index = means.argmin()

        # 取出均值最小的一维数组
        min_arr = direct_distance[min_index]
        return min_arr

    def compute_cluster_heart_and_r(self):
        log.debug("Computing cluster hearts and radii.")
        self.heart_dictionary = {}
        cluster_heart = []
        cluster_radius = []
        # 使用groupby方法将有相同type值的实例分离出来放到一个新dataframe中
        grouped = self.data_full_feature.groupby("type")
        new_dfs = [grouped.get_group(x) for x in grouped.groups]
        for new_df in new_dfs:
            heart = new_df.drop("type", axis=1).mean().to_frame().transpose()
            cluster_heart.append(heart)
            key = new_df.head(1).iloc[0]["type"]
            log.debug(f"Calculated heart for cluster type {key}.")
            self.heart_dictionary[key] = heart
            array_1 = self.biaozhunhua(new_df.drop("type", axis=1))
            array_2 = self.biaozhunhua(heart)
            distances = np.linalg.norm(array_1 - array_2[0], axis=1)
            r = np.max(distances)
            cluster_radius.append(r)
        return cluster_heart, cluster_radius

    def compute_yloss(self, cfs, desired_range, desired_class):

        arr = desired_class
        cfs = self.biaozhunhua(cfs)
        y_loss = self.clf.decision_function(cfs) - arr
        return y_loss

    def computelof_loss(self, cf_instance):
        df_query = pd.DataFrame(cf_instance)
        df_query.columns = self.no_type_df.columns.tolist()
        orinignal_cf = self.scaler.transform(df_query)

        lof_score = -self.predict_lof(
            orinignal_cf
        )  # 此函数表示越小越异常，负数为异常，所以前面加个负号
        return lof_score

    def predict_lof(self, test_data):
        lof_scores = self.model_lof.decision_function(test_data)
        return lof_scores

    def compute_proximity_loss(self, xcf):
        """计算多样性损失"""
        xcf = self.biaozhunhua(xcf)
        distances = pdist(xcf)
        mean = np.mean(distances)
        mean = 1 / (1 + mean)
        return mean

    def mate(self, k1, k2, features_to_vary, query_instance):
        # breakpoint()
        # log.debug(f"Mating two parents to create an offspring.")
        """这段 Python 代码实现了遗传算法中的交叉（mate）操作，用于生成新的孩子个体。具体来说，它接收两个父亲个体 k1 和 k2，
        以及一些特征名列表 features_to_vary 和查询实例 query_instance。
        它通过将 k1 和 k2 的基因进行混合，生成一个新的孩子个体 one_init，并返回该个体。
        在混合过程中，每个特征会被分别处理，具体操作如下：
        从 k1 和 k2 中获取当前特征的基因值 gp1 和 gp2。
        随机生成一个概率值 prob，如果 prob 小于 0.40，则从 k1 中选择该基因，否则如果 prob 小于 0.80，则从 k2 中选择该基因，
        否则从当前特征的范围中随机选择一个基因，作为新的孩子个体的该特征基因。这样做是为了保证新生代个体的多样性。
        如果当前特征名在 features_to_vary 列表中，则说明该特征是可变的，需要进行基因突变来保持多样性。
        如果该特征是连续的，则从该特征的范围中随机选择一个基因值，否则从该特征的取值范围中随机选择一个基因值。
        返回新的孩子个体 one_init。
        总之，这个 mate 函数是遗传算法中的一个关键部分，通过混合两个父亲的基因，生成新的孩子个体，同时加入了基因突变来保证后代个体的多样性，
        从而实现了优良个体的筛选和多样性的维护。"""
        # chromosome for offspring全零数组存储孩子个体
        one_init = np.zeros(self.no_type_df.shape[1])
        for j in range(self.no_type_df.shape[1]):
            gp1 = k1[j]
            gp2 = k2[j]
            feat_name = self.no_type_df.columns.tolist()[j]
            new_gp1 = np.random.uniform(0.8 * gp1, 1.2 * gp1)
            new_gp2 = np.random.uniform(0.8 * gp2, 1.2 * gp2)

            # random probability
            prob = random.random()

            if prob < 0.4:
                # if prob is less than 0.40, insert gene from parent 1
                one_init[j] = new_gp1
            elif prob < 0.8:
                # if prob is between 0.40 and 0.80, insert gene from parent 2
                one_init[j] = new_gp2
            else:

                # otherwise insert random gene(mutate) for maintaining diversity
                if feat_name in features_to_vary:
                    if feat_name in self.continuous_feature_names:
                        one_init[j] = np.random.uniform(
                            self.feature_range[feat_name][0],
                            self.feature_range[feat_name][1],
                        )
                    else:
                        one_init[j] = np.random.choice(self.feature_range[feat_name])
                else:
                    one_init[j] = query_instance[j]
        return one_init
        # a1 = self.compute_loss(k1.reshape(1,11),[],0)[0][1]
        # b1 = self.compute_loss(k2.reshape(1, 11), [], 0)[0][1]
        # c1 = self.compute_loss(one_init.reshape(1, 11), [], 0)[0][1]
        #
        # if a1 <= b1:
        #     if a1 <= c1:
        #         return k1
        #     elif c1 <= b1:
        #         return one_init
        #     else:
        #         return k2
        # else:
        #     if b1 <= c1:
        #         return k2
        #     else:
        #         return one_init
        # return one_init


# start_time = time.time()
# pd.set_option('display.max_columns', 1000)
# pd.set_option('display.width', 1000)
# pd.set_option('display.max_fcolwidth', 1000)
log.info("Script execution started.")
mysuanfa = Mysuanfa()
mysuanfa.generate_counterfactuals(mysuanfa.query_instance_notype, 20)
# end_time = time.time()
log.info("Script execution finished.")
spline = make_interp_spline(mysuanfa.x, mysuanfa.y, k=3)
x_smooth = np.linspace(min(mysuanfa.x), max(mysuanfa.x), 200)
plt.plot(
    x_smooth, spline(x_smooth), marker="o", markersize=4, linestyle="-", linewidth=1
)
plt.xlabel("The number of iterations")
plt.ylabel("Loss function")

plt.title("GAI")
plt.show()
