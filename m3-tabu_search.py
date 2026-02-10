import json
import math
import random
import copy
from typing import List, Dict, Tuple, Set
from collections import deque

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

# ==================== 邻域操作符 ====================

def swap_neighborhood(route: List[int]) -> List[List[int]]:
    """交换邻域：交换两个客户的位置"""
    neighbors = []
    customers_only = route[1:-1]
    
    for i in range(len(customers_only)):
        for j in range(i + 1, len(customers_only)):
            neighbor = route.copy()
            neighbor[i + 1], neighbor[j + 1] = neighbor[j + 1], neighbor[i + 1]
            neighbors.append(neighbor)
    
    return neighbors

def two_opt_neighborhood(route: List[int]) -> List[List[int]]:
    """2-opt邻域：反转路径中的一段"""
    neighbors = []
    customers_only = route[1:-1]
    
    for i in range(len(customers_only)):
        for j in range(i + 1, len(customers_only)):
            neighbor = route.copy()
            # 反转从i到j的段
            neighbor[i + 1:j + 2] = reversed(neighbor[i + 1:j + 2])
            neighbors.append(neighbor)
    
    return neighbors

def insertion_neighborhood(route: List[int]) -> List[List[int]]:
    """插入邻域：将一个客户插入到另一个位置"""
    neighbors = []
    customers_only = route[1:-1]
    
    for i in range(len(customers_only)):
        for j in range(len(customers_only)):
            if i != j:
                neighbor = route.copy()
                customer = neighbor.pop(i + 1)
                neighbor.insert(j + 1, customer)
                neighbors.append(neighbor)
    
    return neighbors

def or_opt_neighborhood(route: List[int], k: int = 2) -> List[List[int]]:
    """Or-opt邻域：移动k个连续的客户到另一个位置"""
    neighbors = []
    customers_only = route[1:-1]
    
    if len(customers_only) < k + 1:
        return neighbors
    
    for i in range(len(customers_only) - k + 1):
        # 提取k个连续的客户
        segment = customers_only[i:i + k]
        remaining = customers_only[:i] + customers_only[i + k:]
        
        # 尝试插入到所有可能的位置
        for j in range(len(remaining) + 1):
            neighbor = [0] + remaining[:j] + segment + remaining[j:] + [0]
            neighbors.append(neighbor)
    
    return neighbors

# ==================== 禁忌搜索主类 ====================

class TabuSearch:
    def __init__(self, customers: List[Dict],
                 distance_weight: float = 0.9,
                 time_penalty_weight: float = 0.1,
                 num_iterations: int = 1000,
                 tabu_tenure: int = 20,
                 neighborhood_type: str = 'swap',
                 aspiration_criterion: bool = True,
                 max_candidates: int = 50):
        self.customers = customers
        self.customer_dict = {c['CUST_NO']: c for c in customers}
        self.distance_weight = distance_weight
        self.time_penalty_weight = time_penalty_weight
        self.num_iterations = num_iterations
        self.tabu_tenure = tabu_tenure
        self.neighborhood_type = neighborhood_type
        self.aspiration_criterion = aspiration_criterion
        self.max_candidates = max_candidates
        
        # 禁忌表：存储最近访问过的移动
        self.tabu_list = deque(maxlen=tabu_tenure)
        
        # 记录最优解
        self.best_solution = None
        self.best_cost = float('inf')
        self.current_solution = None
        self.current_cost = float('inf')
        
        # 记录历史
        self.iteration_costs = []
    
    def get_move_signature(self, route1: List[int], route2: List[int]) -> Tuple:
        """获取移动的特征（用于禁忌表）"""
        customers_only1 = route1[1:-1]
        customers_only2 = route2[1:-1]
        
        # 找出不同的位置
        differences = []
        for i, (c1, c2) in enumerate(zip(customers_only1, customers_only2)):
            if c1 != c2:
                differences.append((i, c1, c2))
        
        # 根据移动类型生成特征
        if len(differences) == 2:
            # 交换移动
            return ('swap', tuple(sorted([differences[0][1], differences[1][1]])))
        elif len(differences) > 2:
            # 其他移动（2-opt, 插入等）
            return (self.neighborhood_type, tuple(customers_only2))
        else:
            return (self.neighborhood_type, tuple(customers_only2))
    
    def is_tabu(self, move_signature: Tuple) -> bool:
        """检查移动是否在禁忌表中"""
        return move_signature in self.tabu_list
    
    def generate_neighborhood(self, route: List[int]) -> List[List[int]]:
        """生成邻域解（优化版本：对于大规模问题，增加候选解数量并智能选择）"""
        num_customers = len([c for c in self.customers if c['CUST_NO'] != 0])
        
        # 对于大规模问题，使用混合邻域但限制每种类型的数量
        if num_customers > 50:
            # 混合使用多种邻域操作，但限制每种类型的数量以提高效率
            neighbors = []
            max_per_type = max(50, num_customers)  # 每种类型最多生成max_per_type个
            
            if self.neighborhood_type == 'swap' or self.neighborhood_type == 'mixed':
                swap_neighbors = swap_neighborhood(route)
                if len(swap_neighbors) > max_per_type:
                    neighbors.extend(random.sample(swap_neighbors, max_per_type))
                else:
                    neighbors.extend(swap_neighbors)
            
            if self.neighborhood_type == '2opt' or self.neighborhood_type == 'mixed':
                two_opt_neighbors = two_opt_neighborhood(route)
                if len(two_opt_neighbors) > max_per_type:
                    neighbors.extend(random.sample(two_opt_neighbors, max_per_type))
                else:
                    neighbors.extend(two_opt_neighbors)
            
            if self.neighborhood_type == 'insertion' or self.neighborhood_type == 'mixed':
                insertion_neighbors = insertion_neighborhood(route)
                if len(insertion_neighbors) > max_per_type:
                    neighbors.extend(random.sample(insertion_neighbors, max_per_type))
                else:
                    neighbors.extend(insertion_neighbors)
            
            if self.neighborhood_type == 'or_opt' or self.neighborhood_type == 'mixed':
                or_opt_neighbors = or_opt_neighborhood(route, k=2)
                if len(or_opt_neighbors) > max_per_type:
                    neighbors.extend(random.sample(or_opt_neighbors, max_per_type))
                else:
                    neighbors.extend(or_opt_neighbors)
        else:
            # 小规模问题，使用原始逻辑
            if self.neighborhood_type == 'swap':
                neighbors = swap_neighborhood(route)
            elif self.neighborhood_type == '2opt':
                neighbors = two_opt_neighborhood(route)
            elif self.neighborhood_type == 'insertion':
                neighbors = insertion_neighborhood(route)
            elif self.neighborhood_type == 'or_opt':
                neighbors = or_opt_neighborhood(route, k=2)
            else:
                # 混合邻域
                neighbors = swap_neighborhood(route)
                neighbors.extend(two_opt_neighborhood(route)[:len(neighbors)])
        
        # 对于大规模问题，增加候选解数量并智能选择
        if num_customers > 50:
            # 动态调整候选解数量：至少每个客户2个候选
            adaptive_max_candidates = max(self.max_candidates, num_customers * 2)
            
            if len(neighbors) > adaptive_max_candidates:
                # 智能选择：评估所有邻居，选择混合惩罚最小的候选
                scored_neighbors = []
                for neighbor in neighbors:
                    try:
                        cost = self.evaluate_solution(neighbor)
                        scored_neighbors.append((cost, neighbor))
                    except:
                        continue
                
                # 选择混合惩罚最小的候选
                scored_neighbors.sort(key=lambda x: x[0])
                neighbors = [n for _, n in scored_neighbors[:adaptive_max_candidates]]
        else:
            # 小规模问题，使用原始逻辑
            if len(neighbors) > self.max_candidates:
                neighbors = random.sample(neighbors, self.max_candidates)
        
        return neighbors
    
    def evaluate_solution(self, route: List[int]) -> float:
        """评估解的质量"""
        eval_result = evaluate_route(
            route, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        return eval_result['mixed_penalty']
    
    def solve(self) -> Dict:
        """运行禁忌搜索算法"""
        num_customers = len([c for c in self.customers if c['CUST_NO'] != 0])
        
        # 对于大规模问题，增加迭代次数
        if num_customers > 50:
            adaptive_iterations = max(self.num_iterations, num_customers * 100)
        else:
            adaptive_iterations = self.num_iterations
        
        # 生成初始解（基于混合惩罚）
        print(f"生成初始解...")
        self.current_solution = generate_initial_solution(
            self.customers, 
            self.distance_weight, 
            self.time_penalty_weight
        )
        self.current_cost = self.evaluate_solution(self.current_solution)
        self.best_solution = self.current_solution.copy()
        self.best_cost = self.current_cost
        
        print(f"初始解混合惩罚: {self.best_cost:.2f}")
        print(f"开始禁忌搜索（迭代次数: {adaptive_iterations}，客户数: {num_customers}）...")
        
        no_improvement_count = 0
        
        for iteration in range(adaptive_iterations):
            # 生成邻域
            neighbors = self.generate_neighborhood(self.current_solution)
            
            # 评估所有邻域解
            candidate_solutions = []
            for neighbor in neighbors:
                cost = self.evaluate_solution(neighbor)
                move_signature = self.get_move_signature(self.current_solution, neighbor)
                is_tabu_move = self.is_tabu(move_signature)
                
                candidate_solutions.append({
                    'route': neighbor,
                    'cost': cost,
                    'move': move_signature,
                    'is_tabu': is_tabu_move
                })
            
            # 按成本排序
            candidate_solutions.sort(key=lambda x: x['cost'])
            
            # 选择最佳候选解
            best_candidate = None
            for candidate in candidate_solutions:
                # 如果不是禁忌移动，直接选择
                if not candidate['is_tabu']:
                    best_candidate = candidate
                    break
                # 如果是禁忌移动，但满足渴望准则（比历史最优更好）
                elif self.aspiration_criterion and candidate['cost'] < self.best_cost:
                    best_candidate = candidate
                    break
            
            # 如果没有找到非禁忌解，选择最佳禁忌解（如果允许）
            if best_candidate is None and candidate_solutions:
                best_candidate = candidate_solutions[0]
            
            # 更新当前解
            if best_candidate:
                self.current_solution = best_candidate['route']
                self.current_cost = best_candidate['cost']
                
                # 更新禁忌表
                self.tabu_list.append(best_candidate['move'])
                
                # 更新最优解
                if self.current_cost < self.best_cost:
                    self.best_solution = self.current_solution.copy()
                    self.best_cost = self.current_cost
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
            
            # 记录历史
            self.iteration_costs.append(self.current_cost)
            
            # 输出进度（对于大规模问题，减少输出频率）
            output_interval = 1000 if num_customers > 50 else 100
            if (iteration + 1) % output_interval == 0 or iteration == 0:
                print(f"  迭代 {iteration + 1}/{adaptive_iterations}, "
                     f"当前混合惩罚: {self.current_cost:.2f}, "
                     f"最优混合惩罚: {self.best_cost:.2f}")
        
        # 返回最优解
        final_eval = evaluate_route(
            self.best_solution, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        
        return final_eval

def process_instance_tabu_search(instance_data: Dict,
                                distance_weight: float = 0.9,
                                time_penalty_weight: float = 0.1,
                                num_iterations: int = 1000,
                                tabu_tenure: int = 20,
                                neighborhood_type: str = 'swap',
                                aspiration_criterion: bool = True,
                                max_candidates: int = 50) -> Dict:
    """使用禁忌搜索算法处理单个实例"""
    customers = instance_data['customers']
    example_name = instance_data['example_name']
    
    print(f"\n正在使用禁忌搜索算法处理实例: {example_name}")
    print(f"客户总数: {len(customers)} (包含仓库)")
    
    ts = TabuSearch(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_penalty_weight,
        num_iterations=num_iterations,
        tabu_tenure=tabu_tenure,
        neighborhood_type=neighborhood_type,
        aspiration_criterion=aspiration_criterion,
        max_candidates=max_candidates
    )
    
    solution = ts.solve()
    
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

def process_all_instances_tabu_search(input_file: str,
                                     distance_weight: float = 0.9,
                                     time_penalty_weight: float = 0.1,
                                     num_iterations: int = 1000,
                                     tabu_tenure: int = 20,
                                     neighborhood_type: str = 'swap',
                                     aspiration_criterion: bool = True,
                                     max_candidates: int = 50):
    """使用禁忌搜索算法处理所有实例"""
    with open(input_file, 'r', encoding='utf-8') as f:
        instances = json.load(f)
    
    solutions = []
    valid_solutions = []
    
    for instance in instances:
        result = process_instance_tabu_search(
            instance, distance_weight, time_penalty_weight,
            num_iterations, tabu_tenure, neighborhood_type,
            aspiration_criterion, max_candidates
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
    num_iterations = 10000  # 迭代次数
    tabu_tenure = 20  # 禁忌期限
    neighborhood_type = 'swap'  # 邻域类型：'swap', '2opt', 'insertion', 'or_opt', 'mixed'
    aspiration_criterion = True  # 是否使用渴望准则
    max_candidates = 50  # 每代评估的最大候选解数量
    
    # 处理所有实例
    process_all_instances_tabu_search(
        input_file, distance_weight, time_penalty_weight,
        num_iterations, tabu_tenure, neighborhood_type,
        aspiration_criterion, max_candidates
    )
