import json
import math
import random
import copy
from typing import List, Dict, Tuple, Callable
from collections import defaultdict
from math import factorial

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

def generate_n_random_solutions(customers: List[Dict], n: int) -> List[List[int]]:
    """生成n个随机初始解"""
    solutions = []
    seen_routes = set()
    
    # 计算可能的唯一解的数量（客户数量的阶乘）
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    # 计算最大可能的唯一解数量（避免阶乘过大）
    if num_customers <= 10:
        max_unique = math.factorial(num_customers)
    else:
        max_unique = float('inf')
    
    # 实际需要的解数量不能超过可能的唯一解数量
    target_n = min(n, max_unique) if max_unique != float('inf') else n
    
    # 设置最大尝试次数，避免死循环
    max_attempts = max(target_n * 10, 1000)
    attempts = 0
    
    for _ in range(max_attempts):
        route = generate_random_solution(customers)
        route_tuple = tuple(route)
        if route_tuple not in seen_routes:
            seen_routes.add(route_tuple)
            solutions.append(route)
            if len(solutions) >= target_n:
                break
        attempts += 1
    
    # 如果去重后不够n个，但已经尝试了很多次，说明可能的唯一解数量有限
    if len(solutions) < target_n and attempts >= max_attempts:
        print(f"  警告: 只能生成 {len(solutions)} 个不同的随机解（客户数量={num_customers}，可能的排列组合有限）")
    
    return solutions

# ==================== Destroy操作符 ====================

def destroy_random(route: List[int], num_remove: int) -> Tuple[List[int], List[int]]:
    """随机移除客户"""
    route_copy = route.copy()
    removed = []
    
    # 移除起点和终点（仓库）
    if len(route_copy) > 2:
        customers_only = route_copy[1:-1]
        if len(customers_only) > num_remove:
            removed = random.sample(customers_only, num_remove)
            for cust in removed:
                route_copy.remove(cust)
    
    return route_copy, removed

def destroy_farthest(route: List[int], customers: List[Dict], num_remove: int,
                     distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> Tuple[List[int], List[int]]:
    """移除混合惩罚贡献最大的客户（基于平均混合惩罚）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    removed = []
    
    if len(route_copy) <= 2:
        return route_copy, removed
    
    customers_only = route_copy[1:-1]
    if len(customers_only) <= num_remove:
        return route_copy, removed
    
    # 计算每个客户到路径中其他客户的平均混合惩罚
    mixed_costs = {}
    for i, cust_i in enumerate(customers_only):
        total_mixed_cost = 0.0
        count = 0
        for j, cust_j in enumerate(customers_only):
            if i != j:
                # 计算距离
                distance = calculate_distance(customer_dict[cust_i], customer_dict[cust_j])
                # 简化时间惩罚计算（使用平均时间窗口）
                avg_ready_time = customer_dict[cust_j].get('READY_TIME', 0)
                avg_due_date = customer_dict[cust_j].get('DUE_DATE', 1000)
                # 估算到达时间（使用距离）
                arrival_est = distance
                time_penalty = calculate_time_penalty(arrival_est, avg_due_date, avg_ready_time)
                # 计算混合惩罚
                mixed_cost = distance_weight * distance + time_penalty_weight * time_penalty
                total_mixed_cost += mixed_cost
                count += 1
        mixed_costs[cust_i] = total_mixed_cost / count if count > 0 else 0
    
    # 移除平均混合惩罚最大的客户
    sorted_customers = sorted(customers_only, key=lambda x: mixed_costs[x], reverse=True)
    removed = sorted_customers[:num_remove]
    
    for cust in removed:
        route_copy.remove(cust)
    
    return route_copy, removed

def destroy_time_window_violation(route: List[int], customers: List[Dict], num_remove: int,
                                  distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> Tuple[List[int], List[int]]:
    """移除混合惩罚贡献最大的客户（基于时间窗违反的混合惩罚）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    removed = []
    
    if len(route_copy) <= 2:
        return route_copy, removed
    
    customers_only = route_copy[1:-1]
    if len(customers_only) <= num_remove:
        return route_copy, removed
    
    # 评估当前路径，计算每个客户的混合惩罚贡献
    mixed_penalties = {}
    current_time = 0.0
    prev_customer = customer_dict[route_copy[0]]
    
    for i, customer_id in enumerate(route_copy[1:], 1):
        current_customer = customer_dict[customer_id]
        travel_distance = calculate_distance(prev_customer, current_customer)
        arrival_time = current_time + travel_distance
        
        # 计算时间窗口惩罚
        waiting_time = max(0, current_customer['READY_TIME'] - arrival_time)
        delay_time = max(0, arrival_time - current_customer['DUE_DATE'])
        time_penalty = waiting_time + delay_time
        
        # 计算混合惩罚贡献
        if customer_id != 0:
            mixed_penalty = distance_weight * travel_distance + time_penalty_weight * time_penalty
            mixed_penalties[customer_id] = mixed_penalty
        
        # 早到后等待到READY_TIME再开始服务
        service_start_time = max(arrival_time, current_customer['READY_TIME'])
        departure_time = service_start_time + current_customer.get('SERVICE_TIME', 0)
        current_time = departure_time
        prev_customer = current_customer
    
    # 移除混合惩罚贡献最大的客户
    sorted_customers = sorted(customers_only, key=lambda x: mixed_penalties.get(x, 0), reverse=True)
    removed = sorted_customers[:num_remove]
    
    for cust in removed:
        route_copy.remove(cust)
    
    return route_copy, removed

def destroy_worst(route: List[int], customers: List[Dict], num_remove: int,
                  distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> Tuple[List[int], List[int]]:
    """移除混合惩罚贡献最大的客户"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    removed = []
    
    if len(route_copy) <= 2:
        return route_copy, removed
    
    customers_only = route_copy[1:-1]
    if len(customers_only) <= num_remove:
        return route_copy, removed
    
    # 计算移除每个客户后节省的混合惩罚
    savings = {}
    current_time = 0.0
    prev_customer = customer_dict[route_copy[0]]
    
    for i, customer_id in enumerate(route_copy[1:], 1):
        if customer_id == 0:
            continue
        
        current_customer = customer_dict[customer_id]
        travel_distance = calculate_distance(prev_customer, current_customer)
        arrival_time = current_time + travel_distance
        
        # 计算当前客户的混合惩罚贡献
        waiting_time = max(0, current_customer['READY_TIME'] - arrival_time)
        delay_time = max(0, arrival_time - current_customer['DUE_DATE'])
        time_penalty = waiting_time + delay_time
        
        # 如果这是路径中的客户（不是最后一个），计算移除后的节省
        if i < len(route_copy) - 1 and customer_id in customers_only:
            next_cust = customer_dict[route_copy[i + 1]]
            
            # 移除前：prev -> curr -> next 的混合惩罚
            dist_prev_curr = travel_distance
            dist_curr_next = calculate_distance(current_customer, next_cust)
            arrival_at_next = arrival_time + current_customer.get('SERVICE_TIME', 0) + dist_curr_next
            time_penalty_next = calculate_time_penalty(
                arrival_at_next, next_cust['DUE_DATE'], next_cust['READY_TIME']
            )
            cost_before = (distance_weight * (dist_prev_curr + dist_curr_next) + 
                          time_penalty_weight * (time_penalty + time_penalty_next))
            
            # 移除后：prev -> next 的混合惩罚
            dist_prev_next = calculate_distance(prev_customer, next_cust)
            arrival_at_next_direct = current_time + dist_prev_next
            time_penalty_next_direct = calculate_time_penalty(
                arrival_at_next_direct, next_cust['DUE_DATE'], next_cust['READY_TIME']
            )
            cost_after = (distance_weight * dist_prev_next + 
                         time_penalty_weight * time_penalty_next_direct)
            
            savings[customer_id] = cost_before - cost_after
        
        # 更新当前时间
        service_start_time = max(arrival_time, current_customer['READY_TIME'])
        current_time = service_start_time + current_customer.get('SERVICE_TIME', 0)
        prev_customer = current_customer
    
    # 移除节省混合惩罚最多的客户
    sorted_customers = sorted(customers_only, key=lambda x: savings.get(x, 0), reverse=True)
    removed = sorted_customers[:num_remove]
    
    for cust in removed:
        route_copy.remove(cust)
    
    return route_copy, removed

# ==================== Repair操作符 ====================

def repair_greedy(route: List[int], removed: List[int], customers: List[Dict],
                  distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> List[int]:
    """贪心插入：每次插入混合惩罚最小的位置（优化版本：预计算路径时间）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    
    # 预计算路径上每个位置的时间（避免重复计算）
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    max_candidates = min(50, len(route_copy) - 1) if num_customers > 50 else len(route_copy) - 1
    
    for customer_id in removed:
        best_position = -1
        best_mixed_cost = float('inf')
        
        # 预计算路径时间数组
        route_times = [0.0] * len(route_copy)
        for i in range(len(route_copy) - 1):
            prev = customer_dict[route_copy[i]]
            next_c = customer_dict[route_copy[i + 1]]
            travel_dist = calculate_distance(prev, next_c)
            arrival = route_times[i] + travel_dist
            service_start = max(arrival, next_c.get('READY_TIME', 0))
            route_times[i + 1] = service_start + next_c.get('SERVICE_TIME', 0)
        
        curr_cust = customer_dict[customer_id]
        
        # 对于大规模问题，只考虑部分候选位置（基于距离的最近位置）
        if num_customers > 50:
            # 计算到所有位置的粗略距离，选择最近的max_candidates个位置
            candidate_positions = []
            for pos in range(1, len(route_copy)):
                prev_cust = customer_dict[route_copy[pos - 1]]
                rough_dist = calculate_distance(prev_cust, curr_cust)
                candidate_positions.append((rough_dist, pos))
            candidate_positions.sort()
            candidate_positions = [pos for _, pos in candidate_positions[:max_candidates]]
        else:
            candidate_positions = list(range(1, len(route_copy)))
        
        # 尝试候选插入位置
        for pos in candidate_positions:
            prev_cust = customer_dict[route_copy[pos - 1]]
            next_cust = customer_dict[route_copy[pos]]
            
            # 计算距离成本
            distance_cost = (calculate_distance(prev_cust, curr_cust) + 
                           calculate_distance(curr_cust, next_cust) - 
                           calculate_distance(prev_cust, next_cust))
            
            # 使用预计算的时间
            current_time = route_times[pos - 1]
            travel_to_curr = calculate_distance(prev_cust, curr_cust)
            arrival_at_curr = current_time + travel_to_curr
            time_penalty_curr = calculate_time_penalty(
                arrival_at_curr, curr_cust['DUE_DATE'], curr_cust['READY_TIME']
            )
            
            # 计算混合惩罚
            mixed_cost = distance_weight * distance_cost + time_penalty_weight * time_penalty_curr
            
            if mixed_cost < best_mixed_cost:
                best_mixed_cost = mixed_cost
                best_position = pos
        
        if best_position > 0:
            route_copy.insert(best_position, customer_id)
    
    return route_copy

def repair_regret(route: List[int], removed: List[int], customers: List[Dict], k: int = 2,
                  distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> List[int]:
    """后悔值插入：选择后悔值最大的客户优先插入（基于混合惩罚，优化版本）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    uninserted = removed.copy()
    
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    max_candidates = min(50, len(route_copy) - 1) if num_customers > 50 else len(route_copy) - 1
    
    while uninserted:
        best_customer = None
        best_position = -1
        max_regret = -float('inf')
        
        # 预计算路径时间数组（只计算一次）
        route_times = [0.0] * len(route_copy)
        for i in range(len(route_copy) - 1):
            prev = customer_dict[route_copy[i]]
            next_c = customer_dict[route_copy[i + 1]]
            travel_dist = calculate_distance(prev, next_c)
            arrival = route_times[i] + travel_dist
            service_start = max(arrival, next_c.get('READY_TIME', 0))
            route_times[i + 1] = service_start + next_c.get('SERVICE_TIME', 0)
        
        for customer_id in uninserted:
            curr_cust = customer_dict[customer_id]
            
            # 对于大规模问题，只考虑部分候选位置
            if num_customers > 50:
                candidate_positions = []
                for pos in range(1, len(route_copy)):
                    prev_cust = customer_dict[route_copy[pos - 1]]
                    rough_dist = calculate_distance(prev_cust, curr_cust)
                    candidate_positions.append((rough_dist, pos))
                candidate_positions.sort()
                candidate_positions = [pos for _, pos in candidate_positions[:max_candidates]]
            else:
                candidate_positions = list(range(1, len(route_copy)))
            
            # 计算插入每个候选位置的混合惩罚
            mixed_costs = []
            for pos in candidate_positions:
                prev_cust = customer_dict[route_copy[pos - 1]]
                next_cust = customer_dict[route_copy[pos]]
                
                # 计算距离成本
                distance_cost = (calculate_distance(prev_cust, curr_cust) + 
                               calculate_distance(curr_cust, next_cust) - 
                               calculate_distance(prev_cust, next_cust))
                
                # 使用预计算的时间
                current_time = route_times[pos - 1]
                travel_to_curr = calculate_distance(prev_cust, curr_cust)
                arrival_at_curr = current_time + travel_to_curr
                time_penalty_curr = calculate_time_penalty(
                    arrival_at_curr, curr_cust['DUE_DATE'], curr_cust['READY_TIME']
                )
                
                # 计算混合惩罚
                mixed_cost = distance_weight * distance_cost + time_penalty_weight * time_penalty_curr
                mixed_costs.append((mixed_cost, pos))
            
            if not mixed_costs:
                continue
                
            mixed_costs.sort()
            
            # 计算后悔值（第k好的混合惩罚 - 最好的混合惩罚）
            if len(mixed_costs) >= k:
                regret = mixed_costs[k-1][0] - mixed_costs[0][0]
            else:
                regret = mixed_costs[-1][0] - mixed_costs[0][0] if mixed_costs else 0
            
            if regret > max_regret:
                max_regret = regret
                best_customer = customer_id
                best_position = mixed_costs[0][1]
        
        if best_customer and best_position > 0:
            route_copy.insert(best_position, best_customer)
            uninserted.remove(best_customer)
        else:
            # 如果无法插入，使用贪心
            break
    
    # 剩余客户使用贪心插入（考虑混合惩罚）
    if uninserted:
        route_copy = repair_greedy(route_copy, uninserted, customers, distance_weight, time_penalty_weight)
    
    return route_copy

def repair_time_window_priority(route: List[int], removed: List[int], customers: List[Dict],
                                distance_weight: float = 0.9, time_penalty_weight: float = 0.1) -> List[int]:
    """时间窗优先插入：优先插入时间窗较早的客户（基于混合惩罚，优化版本）"""
    customer_dict = {c['CUST_NO']: c for c in customers}
    route_copy = route.copy()
    
    # 按时间窗开始时间排序
    sorted_removed = sorted(removed, key=lambda x: customer_dict[x]['READY_TIME'])
    
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    max_candidates = min(50, len(route_copy) - 1) if num_customers > 50 else len(route_copy) - 1
    
    for customer_id in sorted_removed:
        best_position = -1
        best_mixed_cost = float('inf')
        
        # 预计算路径时间数组（只计算一次）
        route_times = [0.0] * len(route_copy)
        for i in range(len(route_copy) - 1):
            prev_cust = customer_dict[route_copy[i]]
            next_cust = customer_dict[route_copy[i + 1]]
            travel_distance = calculate_distance(prev_cust, next_cust)
            arrival_time = route_times[i] + travel_distance
            # 早到后等待到READY_TIME再开始服务
            service_start_time = max(arrival_time, next_cust.get('READY_TIME', 0))
            departure_time = service_start_time + next_cust.get('SERVICE_TIME', 0)
            route_times[i + 1] = departure_time
        
        curr_cust = customer_dict[customer_id]
        
        # 对于大规模问题，只考虑部分候选位置
        if num_customers > 50:
            candidate_positions = []
            for pos in range(1, len(route_copy)):
                prev_cust = customer_dict[route_copy[pos - 1]]
                rough_dist = calculate_distance(prev_cust, curr_cust)
                candidate_positions.append((rough_dist, pos))
            candidate_positions.sort()
            candidate_positions = [pos for _, pos in candidate_positions[:max_candidates]]
        else:
            candidate_positions = list(range(1, len(route_copy)))
        
        for pos in candidate_positions:
            prev_cust = customer_dict[route_copy[pos - 1]]
            next_cust = customer_dict[route_copy[pos]]
            
            # 计算距离成本
            distance_cost = (calculate_distance(prev_cust, curr_cust) + 
                           calculate_distance(curr_cust, next_cust) - 
                           calculate_distance(prev_cust, next_cust))
            
            # 使用预计算的时间
            current_time = route_times[pos - 1]
            travel_dist = calculate_distance(prev_cust, curr_cust)
            arrival_time = current_time + travel_dist
            time_penalty = calculate_time_penalty(
                arrival_time, curr_cust['DUE_DATE'], 
                curr_cust['READY_TIME']
            )
            
            # 计算混合惩罚
            mixed_cost = distance_weight * distance_cost + time_penalty_weight * time_penalty
            
            if mixed_cost < best_mixed_cost:
                best_mixed_cost = mixed_cost
                best_position = pos
        
        if best_position > 0:
            route_copy.insert(best_position, customer_id)
    
    return route_copy

# ==================== ALNS主算法 ====================

class ALNS:
    def __init__(self, customers: List[Dict], 
                 distance_weight: float = 0.9,
                 time_penalty_weight: float = 0.1,
                 num_iterations: int = 1000,
                 destroy_ratio: float = 0.3,
                 initial_temperature: float = 1000.0,
                 cooling_rate: float = 0.995):
        self.customers = customers
        self.customer_dict = {c['CUST_NO']: c for c in customers}
        self.distance_weight = distance_weight
        self.time_penalty_weight = time_penalty_weight
        self.num_iterations = num_iterations
        self.destroy_ratio = destroy_ratio
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        
        # Destroy操作符
        self.destroy_operators = [
            ('random', destroy_random),
            ('farthest', destroy_farthest),
            ('time_window', destroy_time_window_violation),
            ('worst', destroy_worst)
        ]
        
        # Repair操作符
        self.repair_operators = [
            ('greedy', repair_greedy),
            ('regret', repair_regret),
            ('time_window_priority', repair_time_window_priority)
        ]
        
        # 自适应权重
        self.destroy_weights = [1.0] * len(self.destroy_operators)
        self.repair_weights = [1.0] * len(self.repair_operators)
        self.destroy_scores = [0.0] * len(self.destroy_operators)
        self.repair_scores = [0.0] * len(self.repair_operators)
        self.destroy_counts = [0] * len(self.destroy_operators)
        self.repair_counts = [0] * len(self.repair_operators)
        
        # 记录
        self.best_solution = None
        self.best_cost = float('inf')
        self.current_solution = None
        self.current_cost = float('inf')
    
    def select_operator(self, weights: List[float]) -> int:
        """根据权重选择操作符（轮盘赌选择）"""
        total_weight = sum(weights)
        if total_weight == 0:
            return random.randint(0, len(weights) - 1)
        
        r = random.uniform(0, total_weight)
        cumulative = 0
        for i, weight in enumerate(weights):
            cumulative += weight
            if r <= cumulative:
                return i
        return len(weights) - 1
    
    def update_weights(self, destroy_idx: int, repair_idx: int, 
                      improvement: str, iteration: int):
        """更新操作符权重"""
        # 更新分数
        if improvement == 'new_best':
            self.destroy_scores[destroy_idx] += 10
            self.repair_scores[repair_idx] += 10
        elif improvement == 'better':
            self.destroy_scores[destroy_idx] += 5
            self.repair_scores[repair_idx] += 5
        elif improvement == 'accept':
            self.destroy_scores[destroy_idx] += 1
            self.repair_scores[repair_idx] += 1
        
        self.destroy_counts[destroy_idx] += 1
        self.repair_counts[repair_idx] += 1
        
        # 每100次迭代更新权重
        if iteration % 100 == 0:
            for i in range(len(self.destroy_operators)):
                if self.destroy_counts[i] > 0:
                    self.destroy_weights[i] = (0.5 * self.destroy_weights[i] + 
                                             0.5 * (self.destroy_scores[i] / self.destroy_counts[i]))
                    self.destroy_scores[i] = 0
                    self.destroy_counts[i] = 0
            
            for i in range(len(self.repair_operators)):
                if self.repair_counts[i] > 0:
                    self.repair_weights[i] = (0.5 * self.repair_weights[i] + 
                                            0.5 * (self.repair_scores[i] / self.repair_counts[i]))
                    self.repair_scores[i] = 0
                    self.repair_counts[i] = 0
    
    def accept_solution(self, new_cost: float, temperature: float) -> bool:
        """模拟退火接受准则"""
        if new_cost < self.current_cost:
            return True
        delta = new_cost - self.current_cost
        return random.random() < math.exp(-delta / temperature)
    
    def solve(self, initial_route: List[int] = None) -> Dict:
        """运行ALNS算法"""
        # 使用提供的初始解，如果没有则生成随机解
        if initial_route is None:
            initial_route = generate_random_solution(self.customers)
        
        self.current_solution = initial_route
        self.best_solution = initial_route.copy()
        
        eval_result = evaluate_route(
            initial_route, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        self.current_cost = eval_result['mixed_penalty']
        self.best_cost = self.current_cost
        
        temperature = self.initial_temperature
        num_customers = len([c for c in self.customers if c['CUST_NO'] != 0])
        # 对于大规模问题，减少destroy_ratio以提高效率
        if num_customers > 50:
            adjusted_destroy_ratio = min(self.destroy_ratio, 0.2)  # 最多移除20%
        else:
            adjusted_destroy_ratio = self.destroy_ratio
        num_remove = max(1, int(num_customers * adjusted_destroy_ratio))
        
        for iteration in range(self.num_iterations):
            # 选择操作符
            destroy_idx = self.select_operator(self.destroy_weights)
            repair_idx = self.select_operator(self.repair_weights)
            
            destroy_name, destroy_func = self.destroy_operators[destroy_idx]
            repair_name, repair_func = self.repair_operators[repair_idx]
            
            # Destroy阶段
            if destroy_name == 'random':
                partial_route, removed = destroy_func(self.current_solution, num_remove)
            else:
                partial_route, removed = destroy_func(
                    self.current_solution, self.customers, num_remove,
                    self.distance_weight, self.time_penalty_weight
                )
            
            # Repair阶段
            if repair_name == 'regret':
                new_route = repair_func(partial_route, removed, self.customers, 2,
                                       self.distance_weight, self.time_penalty_weight)
            else:
                new_route = repair_func(partial_route, removed, self.customers,
                                       self.distance_weight, self.time_penalty_weight)
            
            # 评估新解
            new_eval = evaluate_route(
                new_route, self.customers,
                self.distance_weight, self.time_penalty_weight
            )
            new_cost = new_eval['mixed_penalty']
            
            # 判断改进类型
            improvement = None
            if new_cost < self.best_cost:
                improvement = 'new_best'
                self.best_solution = new_route.copy()
                self.best_cost = new_cost
            elif new_cost < self.current_cost:
                improvement = 'better'
            
            # 接受准则
            if self.accept_solution(new_cost, temperature):
                if improvement is None:
                    improvement = 'accept'
                self.current_solution = new_route
                self.current_cost = new_cost
            
            # 更新权重
            self.update_weights(destroy_idx, repair_idx, improvement or 'reject', iteration)
            
            # 降温
            temperature *= self.cooling_rate
        
        # 评估最终解
        final_eval = evaluate_route(
            self.best_solution, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        
        return final_eval

def solve_with_n_random_init(customers: List[Dict],
                             distance_weight: float = 0.9,
                             time_penalty_weight: float = 0.1,
                             num_random_solutions: int = 10,
                             num_iterations: int = 1000,
                             destroy_ratio: float = 0.3) -> Dict:
    """
    生成n个随机初始解，然后对每个解进行ALNS改进，返回最好的解
    
    Args:
        customers: 客户信息列表
        distance_weight: 距离权重（默认0.9）
        time_penalty_weight: 时间惩罚权重（默认0.1）
        num_random_solutions: 随机初始解的数量（默认10）
        num_iterations: 每个解的ALNS迭代次数（默认1000）
        destroy_ratio: 破坏比例（默认0.3）
    
    Returns:
        最优解决方案
    """
    print(f"步骤1: 生成 {num_random_solutions} 个随机初始解...")
    random_solutions = generate_n_random_solutions(customers, num_random_solutions)
    print(f"步骤2: 对 {len(random_solutions)} 个解进行ALNS改进（每个解迭代 {num_iterations} 次）...")
    
    best_solution = None
    best_cost = float('inf')
    
    for idx, initial_route in enumerate(random_solutions):
        print(f"  改进解 {idx + 1}/{len(random_solutions)}...")
        
        # 为每个解创建新的ALNS实例
        alns = ALNS(
            customers,
            distance_weight=distance_weight,
            time_penalty_weight=time_penalty_weight,
            num_iterations=num_iterations,
            destroy_ratio=destroy_ratio
        )
        
        # 对当前初始解进行ALNS改进
        improved_solution = alns.solve(initial_route=initial_route)
        
        current_cost = improved_solution['mixed_penalty']
        if current_cost < best_cost:
            best_cost = current_cost
            best_solution = improved_solution
            print(f"    找到更好的解，混合惩罚: {best_cost:.2f}")
    
    if best_solution is None:
        # 如果没有改进，返回第一个解
        alns = ALNS(customers, distance_weight, time_penalty_weight, num_iterations, destroy_ratio)
        best_solution = alns.solve(initial_route=random_solutions[0])
    
    print(f"最终最优解混合惩罚: {best_solution['mixed_penalty']:.2f}")
    return best_solution

def process_instance_alns_random_init(instance_data: Dict,
                                     distance_weight: float = 0.9,
                                     time_penalty_weight: float = 0.1,
                                     num_random_solutions: int = 10,
                                     num_iterations: int = 1000) -> Dict:
    """使用随机初始解+ALNS算法处理单个实例"""
    customers = instance_data['customers']
    example_name = instance_data['example_name']
    
    print(f"\n正在使用随机初始解+ALNS算法处理实例: {example_name}")
    print(f"客户总数: {len(customers)} (包含仓库)")
    
    solution = solve_with_n_random_init(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_penalty_weight,
        num_random_solutions=num_random_solutions,
        num_iterations=num_iterations
    )
    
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

def process_all_instances_alns_random_init(input_file: str,
                                           distance_weight: float = 0.9,
                                           time_penalty_weight: float = 0.1,
                                           num_random_solutions: int = 10,
                                           num_iterations: int = 1000):
    """使用随机初始解+ALNS算法处理所有实例"""
    with open(input_file, 'r', encoding='utf-8') as f:
        instances = json.load(f)
    
    solutions = []
    valid_solutions = []
    
    for instance in instances:
        result = process_instance_alns_random_init(
            instance, distance_weight, time_penalty_weight,
            num_random_solutions, num_iterations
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
    # input_file = "/home/yuhao/project/tsp/dataset/SolomonTSPTW/solomon_rc.json
    input_file = "/home/yuhao/project/tsp/dataset/Dumas/dumas.json"
    
    # 设置参数
    distance_weight = 0.9  # 距离权重（默认0.9）
    time_penalty_weight = 0.1  # 时间惩罚权重（默认0.1）
    num_random_solutions = 5  # 随机初始解的数量
    num_iterations = 1000  # 每个解的ALNS迭代次数
    
    # 处理所有实例
    process_all_instances_alns_random_init(
        input_file, distance_weight, time_penalty_weight,
        num_random_solutions, num_iterations
    )
