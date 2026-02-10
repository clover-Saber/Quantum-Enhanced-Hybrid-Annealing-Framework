import json
import math
import random
import copy
from typing import List, Dict, Tuple
from collections import defaultdict

def calculate_distance(customer_i: Dict, customer_j: Dict) -> float:
    """计算两个客户之间的欧几里得距离"""
    x1, y1 = customer_i['XCOORD'], customer_i['YCOORD']
    x2, y2 = customer_j['XCOORD'], customer_j['YCOORD']
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def calculate_time_penalty(arrival_time: float, due_date: float, ready_time: float) -> float:
    """
    计算时间窗口惩罚（等待和延误权重一致）
    
    Args:
        arrival_time: 到达时间
        due_date: 截止时间
        ready_time: 最早服务时间
    
    Returns:
        时间惩罚值（等待时间 + 延误时间）
    """
    waiting = max(0, ready_time - arrival_time)  # 等待时间
    delay = max(0, arrival_time - due_date)     # 延误时间
    return waiting + delay

def evaluate_route(route: List[int], customers: List[Dict], 
                  distance_weight: float = 0.9, 
                  time_penalty_weight: float = 0.1) -> Dict:
    """
    评估路径的质量
    
    Args:
        route: 客户访问顺序
        customers: 客户信息列表
        distance_weight: 距离权重（默认0.9）
        time_penalty_weight: 时间惩罚权重（默认0.1）
    
    Returns:
        包含路径评估信息的字典
    """
    customer_dict = {c['CUST_NO']: c for c in customers}
    
    total_distance = 0.0
    total_waiting_time = 0.0
    total_delay_time = 0.0
    current_time = 0.0
    customer_count = 0
    
    prev_customer = customer_dict[route[0]]
    
    for customer_id in route[1:]:
        current_customer = customer_dict[customer_id]
        travel_distance = calculate_distance(prev_customer, current_customer)
        arrival_time = current_time + travel_distance
        
        waiting_time = max(0, current_customer['READY_TIME'] - arrival_time)
        delay_time = max(0, arrival_time - current_customer['DUE_DATE'])
        service_start_time = max(arrival_time, current_customer['READY_TIME'])
        departure_time = service_start_time + current_customer.get('SERVICE_TIME', 0)
        
        total_distance += travel_distance
        total_waiting_time += waiting_time
        total_delay_time += delay_time
        customer_count += 1
        
        current_time = departure_time
        prev_customer = current_customer
    
    # 计算平均值
    avg_distance = total_distance / customer_count if customer_count > 0 else 0.0
    avg_waiting_time = total_waiting_time / customer_count if customer_count > 0 else 0.0
    avg_delay_time = total_delay_time / customer_count if customer_count > 0 else 0.0
    
    # 混合惩罚 = distance_weight * 总距离 + time_penalty_weight * (总等待 + 总延误)
    mixed_penalty = distance_weight * total_distance + time_penalty_weight * (total_waiting_time + total_delay_time)
    
    return {
        'route': route,
        'total_distance': round(total_distance, 2),
        'avg_distance': round(avg_distance, 2),
        'total_waiting_time': round(total_waiting_time, 2),
        'avg_waiting_time': round(avg_waiting_time, 2),
        'total_delay_time': round(total_delay_time, 2),
        'avg_delay_time': round(avg_delay_time, 2),
        'mixed_penalty': round(mixed_penalty, 2),
        'customer_count': customer_count
    }

def generate_random_solution(customers: List[Dict]) -> List[int]:
    """生成随机初始解"""
    unvisited = [c['CUST_NO'] for c in customers if c['CUST_NO'] != 0]
    random.shuffle(unvisited)
    route = [0] + unvisited + [0]  # 从仓库开始，随机访问所有客户，回到仓库
    return route

def generate_initial_solution(customers: List[Dict], 
                              distance_weight: float = 0.9,
                              time_penalty_weight: float = 0.1) -> List[int]:
    """生成初始解（基于混合惩罚的贪心）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    unvisited = [c['CUST_NO'] for c in customers if c['CUST_NO'] != 0]
    route = [0]  # 从仓库开始
    current = 0
    current_time = 0.0  # 当前时间
    
    while unvisited:
        best_customer = None
        best_cost = float('inf')
        
        for candidate in unvisited:
            # 计算距离
            distance = calculate_distance(customer_dict[current], customer_dict[candidate])
            
            # 计算到达时间
            arrival_time = current_time + distance
            
            # 计算时间窗口惩罚
            time_penalty = calculate_time_penalty(
                arrival_time,
                customer_dict[candidate]['DUE_DATE'],
                customer_dict[candidate]['READY_TIME']
            )
            
            # 计算混合惩罚
            cost = distance_weight * distance + time_penalty_weight * time_penalty
            
            if cost < best_cost:
                best_cost = cost
                best_customer = candidate
        
        if best_customer is not None:
            route.append(best_customer)
            unvisited.remove(best_customer)
            
            # 更新当前时间和位置
            distance = calculate_distance(customer_dict[current], customer_dict[best_customer])
            arrival_time = current_time + distance
            service_start_time = max(arrival_time, customer_dict[best_customer]['READY_TIME'])
            current_time = service_start_time + customer_dict[best_customer].get('SERVICE_TIME', 0)
            current = best_customer
        else:
            # 如果没有找到合适的客户，使用最近邻作为备选
            nearest = min(unvisited, 
                         key=lambda x: calculate_distance(customer_dict[current], customer_dict[x]))
            route.append(nearest)
            unvisited.remove(nearest)
            
            # 更新当前时间和位置（考虑服务时间和等待）
            distance = calculate_distance(customer_dict[current], customer_dict[nearest])
            arrival_time = current_time + distance
            service_start_time = max(arrival_time, customer_dict[nearest]['READY_TIME'])
            current_time = service_start_time + customer_dict[nearest].get('SERVICE_TIME', 0)
            current = nearest
    
    route.append(0)  # 回到仓库
    return route

def generate_initial_population(customers: List[Dict], population_size: int,
                               distance_weight: float = 0.9,
                               time_penalty_weight: float = 0.1) -> List[List[int]]:
    """生成初始种群"""
    population = []
    seen_routes = set()
    
    # 至少包含一个基于混合惩罚的贪心解
    greedy_solution = generate_initial_solution(customers, distance_weight, time_penalty_weight)
    route_tuple = tuple(greedy_solution)
    seen_routes.add(route_tuple)
    population.append(greedy_solution)
    
    # 计算可能的唯一解的数量
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    if num_customers <= 10:
        max_unique = math.factorial(num_customers)
    else:
        max_unique = float('inf')
    
    target_size = min(population_size, max_unique) if max_unique != float('inf') else population_size
    max_attempts = max(target_size * 10, 1000)
    
    # 生成剩余的随机解
    for _ in range(max_attempts):
        route = generate_random_solution(customers)
        route_tuple = tuple(route)
        if route_tuple not in seen_routes:
            seen_routes.add(route_tuple)
            population.append(route)
            if len(population) >= target_size:
                break
    
    if len(population) < target_size:
        print(f"  警告: 只能生成 {len(population)} 个不同的初始解（客户数量={num_customers}）")
    
    return population

# ==================== 遗传算法操作符 ====================

def tournament_selection(population: List[List[int]], fitness_scores: List[float], 
                       tournament_size: int = 3) -> List[int]:
    """锦标赛选择"""
    tournament_indices = random.sample(range(len(population)), min(tournament_size, len(population)))
    tournament_fitness = [(fitness_scores[i], i) for i in tournament_indices]
    tournament_fitness.sort()  # 按适应度排序（越小越好）
    return population[tournament_fitness[0][1]]

def order_crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
    """顺序交叉（OX）"""
    # 移除起点和终点的仓库（0）
    p1_route = parent1[1:-1]
    p2_route = parent2[1:-1]
    
    # 随机选择交叉点
    n = len(p1_route)
    if n < 2:
        return parent1.copy(), parent2.copy()
    
    start = random.randint(0, n - 1)
    end = random.randint(start + 1, n)
    
    # 创建子代1
    child1_route = [None] * n
    child1_route[start:end] = p1_route[start:end]
    
    # 从parent2填充剩余位置
    p2_remaining = [x for x in p2_route if x not in child1_route[start:end]]
    idx = 0
    for i in range(n):
        if child1_route[i] is None:
            child1_route[i] = p2_remaining[idx]
            idx += 1
    
    # 创建子代2
    child2_route = [None] * n
    child2_route[start:end] = p2_route[start:end]
    
    # 从parent1填充剩余位置
    p1_remaining = [x for x in p1_route if x not in child2_route[start:end]]
    idx = 0
    for i in range(n):
        if child2_route[i] is None:
            child2_route[i] = p1_remaining[idx]
            idx += 1
    
    child1 = [0] + child1_route + [0]
    child2 = [0] + child2_route + [0]
    
    return child1, child2

def partially_mapped_crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
    """部分映射交叉（PMX）"""
    # 移除起点和终点的仓库（0）
    p1_route = parent1[1:-1]
    p2_route = parent2[1:-1]
    
    n = len(p1_route)
    if n < 2:
        return parent1.copy(), parent2.copy()
    
    # 随机选择交叉点
    start = random.randint(0, n - 1)
    end = random.randint(start + 1, n)
    
    # 创建子代1
    child1_route = [None] * n
    child1_route[start:end] = p1_route[start:end]
    
    # 建立映射关系
    mapping = {}
    for i in range(start, end):
        if p2_route[i] not in child1_route[start:end]:
            mapping[p1_route[i]] = p2_route[i]
    
    # 填充剩余位置
    for i in range(n):
        if child1_route[i] is None:
            value = p2_route[i]
            while value in child1_route[start:end]:
                value = mapping.get(value, value)
            child1_route[i] = value
    
    # 创建子代2（类似过程）
    child2_route = [None] * n
    child2_route[start:end] = p2_route[start:end]
    
    mapping = {}
    for i in range(start, end):
        if p1_route[i] not in child2_route[start:end]:
            mapping[p2_route[i]] = p1_route[i]
    
    for i in range(n):
        if child2_route[i] is None:
            value = p1_route[i]
            while value in child2_route[start:end]:
                value = mapping.get(value, value)
            child2_route[i] = value
    
    child1 = [0] + child1_route + [0]
    child2 = [0] + child2_route + [0]
    
    return child1, child2

def swap_mutation(route: List[int], mutation_rate: float = 0.1) -> List[int]:
    """交换变异：随机交换两个客户的位置"""
    mutated = route.copy()
    
    if random.random() < mutation_rate and len(mutated) > 3:  # 至少要有2个客户
        customers_only = mutated[1:-1]
        if len(customers_only) >= 2:
            idx1, idx2 = random.sample(range(len(customers_only)), 2)
            customers_only[idx1], customers_only[idx2] = customers_only[idx2], customers_only[idx1]
            mutated = [0] + customers_only + [0]
    
    return mutated

def inversion_mutation(route: List[int], mutation_rate: float = 0.1) -> List[int]:
    """倒置变异：随机选择一段路径并倒置"""
    mutated = route.copy()
    
    if random.random() < mutation_rate and len(mutated) > 3:
        customers_only = mutated[1:-1]
        if len(customers_only) >= 2:
            start = random.randint(0, len(customers_only) - 1)
            end = random.randint(start + 1, len(customers_only))
            customers_only[start:end] = reversed(customers_only[start:end])
            mutated = [0] + customers_only + [0]
    
    return mutated

def insertion_mutation(route: List[int], mutation_rate: float = 0.1) -> List[int]:
    """插入变异：随机选择一个客户并插入到另一个位置"""
    mutated = route.copy()
    
    if random.random() < mutation_rate and len(mutated) > 3:
        customers_only = mutated[1:-1]
        if len(customers_only) >= 2:
            idx = random.randint(0, len(customers_only) - 1)
            customer = customers_only.pop(idx)
            new_pos = random.randint(0, len(customers_only))
            customers_only.insert(new_pos, customer)
            mutated = [0] + customers_only + [0]
    
    return mutated

# ==================== 遗传算法主类 ====================

class GeneticAlgorithm:
    def __init__(self, customers: List[Dict],
                 distance_weight: float = 0.9,
                 time_penalty_weight: float = 0.1,
                 population_size: int = 100,
                 num_generations: int = 500,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 elite_size: int = 10,
                 tournament_size: int = 3,
                 crossover_type: str = 'ox'):
        self.customers = customers
        self.customer_dict = {c['CUST_NO']: c for c in customers}
        self.distance_weight = distance_weight
        self.time_penalty_weight = time_penalty_weight
        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.crossover_type = crossover_type
        
        self.population = []
        self.fitness_scores = []
        self.best_solution = None
        self.best_fitness = float('inf')
        self.generation_best_fitness = []
    
    def evaluate_population(self):
        """评估整个种群"""
        self.fitness_scores = []
        for individual in self.population:
            eval_result = evaluate_route(
                individual, self.customers,
                self.distance_weight, self.time_penalty_weight
            )
            fitness = eval_result['mixed_penalty']
            self.fitness_scores.append(fitness)
            
            # 更新最优解
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_solution = individual.copy()
    
    def select_parents(self) -> Tuple[List[int], List[int]]:
        """选择两个父代"""
        parent1 = tournament_selection(self.population, self.fitness_scores, self.tournament_size)
        parent2 = tournament_selection(self.population, self.fitness_scores, self.tournament_size)
        return parent1, parent2
    
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """交叉操作"""
        if random.random() < self.crossover_rate:
            if self.crossover_type == 'ox':
                return order_crossover(parent1, parent2)
            elif self.crossover_type == 'pmx':
                return partially_mapped_crossover(parent1, parent2)
            else:
                return order_crossover(parent1, parent2)
        else:
            return parent1.copy(), parent2.copy()
    
    def mutate(self, individual: List[int]) -> List[int]:
        """变异操作"""
        mutation_type = random.choice(['swap', 'inversion', 'insertion'])
        
        if mutation_type == 'swap':
            return swap_mutation(individual, self.mutation_rate)
        elif mutation_type == 'inversion':
            return inversion_mutation(individual, self.mutation_rate)
        else:
            return insertion_mutation(individual, self.mutation_rate)
    
    def get_elite(self) -> List[List[int]]:
        """获取精英个体"""
        # 按适应度排序
        sorted_population = sorted(
            zip(self.population, self.fitness_scores),
            key=lambda x: x[1]
        )
        elite = [ind for ind, _ in sorted_population[:self.elite_size]]
        return elite
    
    def solve(self) -> Dict:
        """运行遗传算法"""
        print(f"初始化种群（大小: {self.population_size}）...")
        self.population = generate_initial_population(
            self.customers, self.population_size,
            self.distance_weight, self.time_penalty_weight
        )
        
        print(f"开始进化（代数: {self.num_generations}）...")
        
        for generation in range(self.num_generations):
            # 评估种群
            self.evaluate_population()
            
            # 记录当前代最优适应度
            current_best = min(self.fitness_scores)
            self.generation_best_fitness.append(current_best)
            
            # 输出进度
            if (generation + 1) % 50 == 0 or generation == 0:
                print(f"  代数 {generation + 1}/{self.num_generations}, "
                     f"当前最优适应度: {current_best:.2f}, "
                     f"历史最优适应度: {self.best_fitness:.2f}")
            
            # 精英保留
            elite = self.get_elite()
            
            # 生成新种群
            new_population = elite.copy()
            
            # 生成剩余个体
            while len(new_population) < self.population_size:
                # 选择父代
                parent1, parent2 = self.select_parents()
                
                # 交叉
                child1, child2 = self.crossover(parent1, parent2)
                
                # 变异
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)
            
            self.population = new_population[:self.population_size]
        
        # 最终评估
        self.evaluate_population()
        
        # 返回最优解
        final_eval = evaluate_route(
            self.best_solution, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        
        return final_eval

def process_instance_genetic_algorithm(instance_data: Dict,
                                     distance_weight: float = 0.9,
                                     time_penalty_weight: float = 0.1,
                                     population_size: int = 100,
                                     num_generations: int = 500,
                                     crossover_rate: float = 0.8,
                                     mutation_rate: float = 0.1,
                                     elite_size: int = 10) -> Dict:
    """使用遗传算法处理单个实例"""
    customers = instance_data['customers']
    example_name = instance_data['example_name']
    
    print(f"\n正在使用遗传算法处理实例: {example_name}")
    print(f"客户总数: {len(customers)} (包含仓库)")
    
    ga = GeneticAlgorithm(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_penalty_weight,
        population_size=population_size,
        num_generations=num_generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        elite_size=elite_size
    )
    
    solution = ga.solve()
    
    print(f"\n=== 实例 {example_name} 的统计信息 ===")
    print(f"平均距离: {solution['avg_distance']:.2f}")
    print(f"平均等待时间: {solution['avg_waiting_time']:.2f}")
    print(f"平均延误时间: {solution['avg_delay_time']:.2f}")
    print(f"混合惩罚: {solution['mixed_penalty']:.2f}")
    print("=" * 50)
    
    return {
        'example_name': example_name,
        'solution': solution
    }

def process_all_instances_genetic_algorithm(input_file: str,
                                            distance_weight: float = 0.9,
                                            time_penalty_weight: float = 0.1,
                                            population_size: int = 100,
                                            num_generations: int = 500,
                                            crossover_rate: float = 0.8,
                                            mutation_rate: float = 0.1,
                                            elite_size: int = 10):
    """使用遗传算法处理所有实例"""
    with open(input_file, 'r', encoding='utf-8') as f:
        instances = json.load(f)
    
    solutions = []
    valid_solutions = []
    
    for instance in instances:
        result = process_instance_genetic_algorithm(
            instance, distance_weight, time_penalty_weight,
            population_size, num_generations, crossover_rate,
            mutation_rate, elite_size
        )
        solutions.append(result)
        
        if result.get('solution'):
            valid_solutions.append(result['solution'])
    
    # 计算平均统计信息（每个实例的总值的平均值）
    if valid_solutions:
        n = len(valid_solutions)
        
        # 计算每个实例的总值的平均值（不除以客户数）
        avg_total_distance = sum(s.get('total_distance', 0) for s in valid_solutions) / n
        avg_total_waiting_time = sum(s.get('total_waiting_time', 0) for s in valid_solutions) / n
        avg_total_delay_time = sum(s.get('total_delay_time', 0) for s in valid_solutions) / n
        avg_mixed_penalty = sum(s.get('mixed_penalty', 0) for s in valid_solutions) / n
        avg_customer_count = sum(s.get('customer_count', 0) for s in valid_solutions) / n
        
        print(f"\n{'='*60}")
        print(f"所有实例的平均统计信息（共 {n} 个有效实例）")
        print(f"{'='*60}")
        print(f"平均total_distance: {round(avg_total_distance, 2)}")
        print(f"平均total_waiting_time: {round(avg_total_waiting_time, 2)}")
        print(f"平均total_delay_time: {round(avg_total_delay_time, 2)}")
        print(f"平均mixed_penalty: {round(avg_mixed_penalty, 2)}")
        print(f"平均customer_count: {round(avg_customer_count, 2)}")
        print(f"{'='*60}\n")
    
    return solutions

if __name__ == "__main__":
    # input_file = "/home/yuhao/project/tsp/dataset/SolomonTSPTW/solomon_rc.json"
    input_file = "/home/yuhao/project/tsp/dataset/Dumas/dumas.json"
    
    # 设置参数
    distance_weight = 0.9  # 距离权重（默认0.9）
    time_penalty_weight = 0.1  # 时间惩罚权重（默认0.1）
    population_size = 50  # 种群大小
    num_generations = 5000  # 进化代数
    crossover_rate = 0.8  # 交叉概率
    mutation_rate = 0.1  # 变异概率
    elite_size = 10  # 精英个体数量
    
    # 处理所有实例
    process_all_instances_genetic_algorithm(
        input_file, distance_weight, time_penalty_weight,
        population_size, num_generations, crossover_rate,
        mutation_rate, elite_size
    )
