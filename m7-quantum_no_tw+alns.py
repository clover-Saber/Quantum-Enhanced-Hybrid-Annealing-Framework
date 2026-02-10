import json
import math
import random
from typing import List, Dict, Tuple
try:
    from dimod import BinaryQuadraticModel
    from neal import SimulatedAnnealingSampler
    QUANTUM_AVAILABLE = True
except ImportError:
    QUANTUM_AVAILABLE = False
    print("警告：未安装dimod或neal库，量子退火算法将不可用")

def calculate_distance(customer_i: Dict, customer_j: Dict) -> float:
    """
    计算两个客户之间的欧几里得距离
    
    Args:
        customer_i: 客户i的信息
        customer_j: 客户j的信息
    
    Returns:
        两个客户之间的距离
    """
    x1, y1 = customer_i['XCOORD'], customer_i['YCOORD']
    x2, y2 = customer_j['XCOORD'], customer_j['YCOORD']
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def evaluate_complete_route(route: List[int], customers: List[Dict],
                          distance_weight: float = 0.9,
                          time_weight: float = 0.1) -> Dict:
    """
    评估完整路径的质量（计算距离和时间窗口指标）
    
    Args:
        route: 客户访问顺序
        customers: 客户信息列表
        distance_weight: 距离权重（默认0.9）
        time_weight: 时间权重（默认0.1）
    
    Returns:
        包含路径评估信息的字典
    """
    # 创建客户字典以便快速查找
    customer_dict = {customer['CUST_NO']: customer for customer in customers}
    
    total_distance = 0.0
    total_waiting_time = 0.0
    total_delay_time = 0.0
    current_time = 0.0
    route_details = []
    customer_count = 0  # 统计客户数量（不包括仓库）
    
    prev_customer = customer_dict[0]
    
    for customer_id in route[1:]:
        current_customer = customer_dict[customer_id]
        travel_distance = calculate_distance(prev_customer, current_customer)
        arrival_time = current_time + travel_distance
        
        # 计算等待时间和延误时间
        waiting_time = max(0, current_customer.get('READY_TIME', 0) - arrival_time)
        delay_time = max(0, arrival_time - current_customer.get('DUE_DATE', float('inf')))
        service_start_time = max(arrival_time, current_customer.get('READY_TIME', 0))
        departure_time = service_start_time + current_customer.get('SERVICE_TIME', 0)
        
        total_distance += travel_distance
        total_waiting_time += waiting_time
        total_delay_time += delay_time
        customer_count += 1
        
        route_details.append({
            'customer': customer_id,
            'x': current_customer['XCOORD'],
            'y': current_customer['YCOORD'],
            'arrival_time': round(arrival_time, 2),
            'departure_time': round(departure_time, 2),
            'waiting_time': round(waiting_time, 2),
            'delay_time': round(delay_time, 2),
            'distance_from_prev': round(travel_distance, 2)
        })
        
        current_time = departure_time
        prev_customer = current_customer
    
    # 计算平均值
    avg_distance = total_distance / customer_count if customer_count > 0 else 0.0
    avg_waiting_time = total_waiting_time / customer_count if customer_count > 0 else 0.0
    avg_delay_time = total_delay_time / customer_count if customer_count > 0 else 0.0
    
    # 混合惩罚 = distance_weight * 总距离 + time_weight * (总等待 + 总延误)
    mixed_penalty = distance_weight * total_distance + time_weight * (total_waiting_time + total_delay_time)
    
    return {
        'route': route,
        'route_details': route_details,
        'total_distance': round(total_distance, 2),
        'avg_distance': round(avg_distance, 2),
        'total_waiting_time': round(total_waiting_time, 2),
        'avg_waiting_time': round(avg_waiting_time, 2),
        'total_delay_time': round(total_delay_time, 2),
        'avg_delay_time': round(avg_delay_time, 2),
        'mixed_penalty': round(mixed_penalty, 2),
        'customer_count': customer_count
    }

def solve_tsp_quantum_annealing(customers: List[Dict], 
                               num_reads: int = 1000) -> List[List[int]]:
    """
    使用量子退火算法解决不带时间窗的TSP问题（只考虑距离约束）
    
    Args:
        customers: 客户信息列表
        num_reads: 采样次数
    
    Returns:
        多个解（路径列表）
    """
    if not QUANTUM_AVAILABLE:
        raise RuntimeError("量子退火算法需要安装dimod和neal库")
    
    # 创建客户字典以便快速查找
    customer_dict = {customer['CUST_NO']: customer for customer in customers}
    
    N = len(customers)
    
    # 创建二元二次模型
    bqm = BinaryQuadraticModel('BINARY')

    # 初始化变量
    bqm.add_variable(0, -10000)  # 仓库在起点
    for i in range(1, N):
        bqm.add_variable(i, 50000)  # 客户不在起点
        for j in range(1, N):
            bqm.add_variable(i * N + j, -10000)  # 客户在位置j

    P = 50000  # 约束惩罚权重
    
    # 约束1：每个位置只能有一个客户
    for k in range(N):
        for i in range(N-1):
            for j in range(i+1, N):
                bqm.add_interaction(k * N + i, k * N + j, P)
    
    # 约束2：每个客户只能在一个位置
    for k in range(N):
        for i in range(N-1):
            for j in range(i+1, N):
                bqm.add_interaction(i * N + k, j * N + k, P)

    # 目标函数：最小化相邻位置间的距离（不考虑时间窗口）
    for k in range(N-1):
        for i in range(N):
            if (k == 0 and i != 0) or (k != 0 and i == 0):
                continue
            for j in range(1, N):
                if i == j:
                    continue
                ci, cj = customer_dict[i], customer_dict[j]
                distance = calculate_distance(ci, cj)
                # 只考虑距离成本，不考虑时间惩罚
                bqm.add_interaction(i * N + k, j * N + k + 1, distance)

    # 求解并获取多个解
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=num_reads)
    
    # 解析所有解
    quantum_routes = []
    seen_routes = set()
    
    for sample_record in sampleset.data():
        sample = sample_record.sample
        route = []
        for k in range(N):
            for i in range(N):
                if sample.get(i * N + k, 0) == 1:
                    route.append(i)
                    break
        route.append(0)
        
        # 去重（转换为元组用于集合）
        route_tuple = tuple(route)
        if route_tuple not in seen_routes:
            seen_routes.add(route_tuple)
            quantum_routes.append(route)
    
    return quantum_routes

# ==================== ALNS相关函数 ====================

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
                waiting = max(0, avg_ready_time - arrival_est)
                delay = max(0, arrival_est - avg_due_date)
                time_penalty = waiting + delay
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
        waiting_time = max(0, current_customer.get('READY_TIME', 0) - arrival_time)
        delay_time = max(0, arrival_time - current_customer.get('DUE_DATE', float('inf')))
        time_penalty = waiting_time + delay_time
        
        # 计算混合惩罚贡献
        if customer_id != 0:
            mixed_penalty = distance_weight * travel_distance + time_penalty_weight * time_penalty
            mixed_penalties[customer_id] = mixed_penalty
        
        # 早到后等待到READY_TIME再开始服务
        service_start_time = max(arrival_time, current_customer.get('READY_TIME', 0))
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
        waiting_time = max(0, current_customer.get('READY_TIME', 0) - arrival_time)
        delay_time = max(0, arrival_time - current_customer.get('DUE_DATE', float('inf')))
        time_penalty = waiting_time + delay_time
        
        # 如果这是路径中的客户（不是最后一个），计算移除后的节省
        if i < len(route_copy) - 1 and customer_id in customers_only:
            next_cust = customer_dict[route_copy[i + 1]]
            
            # 移除前：prev -> curr -> next 的混合惩罚
            dist_prev_curr = travel_distance
            dist_curr_next = calculate_distance(current_customer, next_cust)
            arrival_at_next = arrival_time + current_customer.get('SERVICE_TIME', 0) + dist_curr_next
            waiting_next = max(0, next_cust.get('READY_TIME', 0) - arrival_at_next)
            delay_next = max(0, arrival_at_next - next_cust.get('DUE_DATE', float('inf')))
            time_penalty_next = waiting_next + delay_next
            cost_before = (distance_weight * (dist_prev_curr + dist_curr_next) + 
                          time_penalty_weight * (time_penalty + time_penalty_next))
            
            # 移除后：prev -> next 的混合惩罚
            dist_prev_next = calculate_distance(prev_customer, next_cust)
            arrival_at_next_direct = current_time + dist_prev_next
            waiting_next_direct = max(0, next_cust.get('READY_TIME', 0) - arrival_at_next_direct)
            delay_next_direct = max(0, arrival_at_next_direct - next_cust.get('DUE_DATE', float('inf')))
            time_penalty_next_direct = waiting_next_direct + delay_next_direct
            cost_after = (distance_weight * dist_prev_next + 
                         time_penalty_weight * time_penalty_next_direct)
            
            savings[customer_id] = cost_before - cost_after
        
        # 更新当前时间
        service_start_time = max(arrival_time, current_customer.get('READY_TIME', 0))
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
            waiting_curr = max(0, curr_cust.get('READY_TIME', 0) - arrival_at_curr)
            delay_curr = max(0, arrival_at_curr - curr_cust.get('DUE_DATE', float('inf')))
            time_penalty_curr = waiting_curr + delay_curr
            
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
                waiting_curr = max(0, curr_cust.get('READY_TIME', 0) - arrival_at_curr)
                delay_curr = max(0, arrival_at_curr - curr_cust.get('DUE_DATE', float('inf')))
                time_penalty_curr = waiting_curr + delay_curr
                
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
    sorted_removed = sorted(removed, key=lambda x: customer_dict[x].get('READY_TIME', 0))
    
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
            waiting = max(0, curr_cust.get('READY_TIME', 0) - arrival_time)
            delay = max(0, arrival_time - curr_cust.get('DUE_DATE', float('inf')))
            time_penalty = waiting + delay
            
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
        # 使用提供的初始解，如果没有则使用简单初始解
        if initial_route is None:
            unvisited = [c['CUST_NO'] for c in self.customers if c['CUST_NO'] != 0]
            initial_route = [0] + unvisited + [0]
        
        self.current_solution = initial_route
        self.best_solution = initial_route.copy()
        
        eval_result = evaluate_complete_route(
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
            new_eval = evaluate_complete_route(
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
        final_eval = evaluate_complete_route(
            self.best_solution, self.customers,
            self.distance_weight, self.time_penalty_weight
        )
        
        return final_eval

def improve_route_with_alns(route: List[int], customers: List[Dict],
                           distance_weight: float = 0.9,
                           time_weight: float = 0.1,
                           num_iterations: int = 200,
                           destroy_ratio: float = 0.3) -> Dict:
    """使用ALNS改进路径"""
    alns = ALNS(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_weight,
        num_iterations=num_iterations,
        destroy_ratio=destroy_ratio
    )
    
    return alns.solve(initial_route=route)

def solve_tsp_quantum_annealing_with_alns(customers: List[Dict],
                                         distance_weight: float = 0.9,
                                         time_weight: float = 0.1,
                                         num_reads: int = 1000,
                                         num_quantum_solutions: int = 10,
                                         alns_iterations: int = 200) -> Dict:
    """
    使用量子退火获取多个解，然后对每个解进行ALNS改进
    
    Args:
        customers: 客户信息列表
        distance_weight: 距离权重（默认0.9）
        time_weight: 时间权重（默认0.1）
        num_reads: 量子退火采样次数
        num_quantum_solutions: 从量子退火中获取的解的数量
        alns_iterations: 对每个解进行ALNS改进的迭代次数
    
    Returns:
        最优解决方案
    """
    if not QUANTUM_AVAILABLE:
        raise RuntimeError("量子退火算法需要安装dimod和neal库")
    
    print(f"步骤1: 使用量子退火获取 {num_quantum_solutions} 个初始解...")
    quantum_routes = solve_tsp_quantum_annealing(customers, num_reads)
    
    # 限制解的数量
    if len(quantum_routes) > num_quantum_solutions:
        quantum_routes = quantum_routes[:num_quantum_solutions]
    
    print(f"步骤2: 对 {len(quantum_routes)} 个解进行ALNS改进（每个解迭代 {alns_iterations} 次）...")
    
    best_solution = None
    best_cost = float('inf')
    
    for idx, route in enumerate(quantum_routes):
        print(f"  改进解 {idx + 1}/{len(quantum_routes)}...")
        improved_solution = improve_route_with_alns(
            route, customers, distance_weight, time_weight, alns_iterations
        )
        
        current_cost = improved_solution['mixed_penalty']
        if current_cost < best_cost:
            best_cost = current_cost
            best_solution = improved_solution
            print(f"    找到更好的解，混合惩罚: {best_cost:.2f}")
    
    if best_solution is None:
        # 如果没有改进，返回第一个量子解
        best_solution = evaluate_complete_route(quantum_routes[0], customers, distance_weight, time_weight)
    
    print(f"最终最优解混合惩罚: {best_solution['mixed_penalty']:.2f}")
    return best_solution

def process_instance_quantum_annealing(instance_data: Dict, 
                                     distance_weight: float = 0.9,
                                     time_weight: float = 0.1,
                                     num_reads: int = 1000) -> Dict:
    """
    使用量子退火算法处理单个实例
    
    Args:
        instance_data: 实例数据
        distance_weight: 距离权重（默认0.9）
        time_weight: 时间权重（默认0.1）
        num_reads: 采样次数
    
    Returns:
        解决方案
    """
    customers = instance_data['customers']
    example_name = instance_data['example_name']
    
    print(f"正在使用量子退火算法处理实例: {example_name}")
    
    try:
        # 使用量子退火+ALNS算法求解
        solution = solve_tsp_quantum_annealing_with_alns(
            customers, distance_weight, time_weight, num_reads, 
            num_quantum_solutions=10, alns_iterations=200
        )
        
        if solution:
            print(f"\n=== 实例 {example_name} 的统计信息 ===")
            print(f"总距离: {solution['total_distance']:.2f}")
            print(f"总等待时间: {solution['total_waiting_time']:.2f}")
            print(f"总延误时间: {solution['total_delay_time']:.2f}")
            print(f"混合惩罚: {solution['mixed_penalty']:.2f}")
            print("=" * 50)
        
        return {
            'example_name': example_name,
            'solution': solution
        }
    except Exception as e:
        print(f"处理实例 {example_name} 时出错: {e}")
        return {
            'example_name': example_name,
            'solution': None,
            'error': str(e)
        }

def get_depot_info_from_original_data(example_name: str) -> Dict:
    """从原始数据文件获取仓库信息"""
    # 尝试从原始数据文件读取
    original_data_files = [
        "/home/yuhao/project/tsp/data/c/data_c_5.json",
        "/home/yuhao/project/tsp/data/c/data_c_20.json"
    ]
    
    for data_file in original_data_files:
        try:
            with open(data_file, 'r', encoding='utf-8') as f:
                instances = json.load(f)
                for instance in instances:
                    if instance.get('example_name') == example_name:
                        for customer in instance.get('customers', []):
                            if customer.get('CUST_NO') == 0:
                                return {
                                    'CUST_NO': 0,
                                    'XCOORD': customer.get('XCOORD', 40),
                                    'YCOORD': customer.get('YCOORD', 50)
                                }
        except:
            continue
    
    # 如果找不到，返回默认值（C205的仓库坐标）
    return {
        'CUST_NO': 0,
        'XCOORD': 40,
        'YCOORD': 50
    }

def convert_time_table_to_customers(time_table_data: Dict) -> Tuple[List[Dict], str]:
    """
    将time_table格式转换为customers格式
    
    Args:
        time_table_data: time_table格式的数据
    
    Returns:
        (customers列表, example_name)
    """
    example_name = time_table_data.get('instance_name', 'UNKNOWN')
    time_table = time_table_data.get('time_table', {})
    
    customers = []
    
    # 提取所有客户信息
    customer_list = []
    for cust_key, cust_data in time_table.items():
        customer_info = cust_data.get('customer_info', {})
        if customer_info:
            customer_list.append(customer_info)
    
    # 按CUST_NO排序
    customer_list.sort(key=lambda x: x.get('CUST_NO', 0))
    
    # 检查是否有客户0（仓库），如果没有则从原始数据获取
    has_depot = any(c.get('CUST_NO') == 0 for c in customer_list)
    
    if not has_depot:
        # 从原始数据获取仓库信息
        depot = get_depot_info_from_original_data(example_name)
        customers.append(depot)
    
    # 添加所有客户（包括客户0，如果存在）
    for customer_info in customer_list:
        customer = {
            'CUST_NO': customer_info.get('CUST_NO'),
            'XCOORD': customer_info.get('XCOORD'),
            'YCOORD': customer_info.get('YCOORD')
        }
        customers.append(customer)
    
    # 确保客户0在最前面
    customers.sort(key=lambda x: x.get('CUST_NO', 0))
    
    return customers, example_name

def process_all_instances_quantum_annealing(input_file: str, 
                                          distance_weight: float = 0.9,
                                          time_weight: float = 0.1,
                                          num_reads: int = 1000,
                                          num_quantum_solutions: int = 10,
                                          alns_iterations: int = 200):
    """
    使用量子退火算法处理所有实例并生成解决方案
    
    Args:
        input_file: 输入文件路径
        distance_weight: 距离权重（默认0.9）
        time_weight: 时间权重（默认0.1）
        num_reads: 采样次数
        num_quantum_solutions: 从量子退火中获取的解的数量
        alns_iterations: 对每个解进行ALNS改进的迭代次数
    """
    # 读取输入数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 判断数据格式：如果是列表，说明是多个实例；如果是字典，说明是单个实例
    if isinstance(data, list):
        instances = data
    else:
        # 单个实例，转换为列表格式
        instances = [data]
    
    # 处理每个实例
    solutions = []
    valid_solutions = []  # 存储有效的解决方案（排除出错的实例）
    
    for instance_data in instances:
        # 判断数据格式并转换
        if 'time_table' in instance_data:
            # time_table格式，需要转换
            customers, example_name = convert_time_table_to_customers(instance_data)
        elif 'customers' in instance_data:
            # 标准格式
            customers = instance_data['customers']
            example_name = instance_data.get('example_name', 'UNKNOWN')
        else:
            print(f"警告：无法识别数据格式，跳过")
            continue
        
        print(f"正在使用量子退火+ALNS算法处理实例: {example_name}")
        print(f"  距离权重: {distance_weight}, 时间权重: {time_weight}")
        try:
            solution_dict = solve_tsp_quantum_annealing_with_alns(
                customers, distance_weight, time_weight, num_reads,
                num_quantum_solutions, alns_iterations
            )
            solution = {
                'example_name': example_name,
                'solution': solution_dict
            }
        except Exception as e:
            print(f"处理实例 {example_name} 时出错: {e}")
            solution = {
                'example_name': example_name,
                'solution': None,
                'error': str(e)
            }
        solutions.append(solution)
        
        # 收集有效解决方案用于统计
        if solution.get('solution') is not None:
            valid_solutions.append(solution['solution'])
    
    # 计算所有实例的平均统计信息（每个实例的总值的平均值）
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
    
    print(f"已处理 {len(solutions)} 个实例")

def main():
    # 检查量子库是否可用
    if not QUANTUM_AVAILABLE:
        print("错误：需要安装dimod和neal库才能运行量子退火算法")
        print("请运行: pip install dimod neal")
        return                           
    
    # 设置参数
    # input_file = "/home/yuhao/project/tsp/dataset/SolomonTSPTW/solomon_rc.json"
    input_file = "/home/yuhao/project/tsp/dataset/Dumas/dumas.json"
    distance_weight = 0.9  # 距离权重（默认0.9）
    time_weight = 0.1  # 时间权重（默认0.1）
    num_reads = 50  # 量子退火采样次数
    num_quantum_solutions = 5  # 从量子退火中获取的解的数量
    alns_iterations = 1000  # 对每个解进行ALNS改进的迭代次数
    
    # 处理所有实例
    process_all_instances_quantum_annealing(
        input_file, 
        distance_weight,
        time_weight,
        num_reads,
        num_quantum_solutions,
        alns_iterations
    )

if __name__ == "__main__":
    main()
