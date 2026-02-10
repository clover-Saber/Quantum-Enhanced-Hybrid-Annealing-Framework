import json
import math
import random
from typing import List, Dict, Tuple
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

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


# ==================== 本地搜索邻域（用于优化 OR-Tools 解） ====================

def swap_neighbor(route: List[int]) -> List[int]:
    """交换邻域：随机交换两个客户的位置（不包含仓库）"""
    if len(route) <= 3:
        return route[:]
    new_route = route[:]
    customers_only = new_route[1:-1]
    if len(customers_only) < 2:
        return new_route
    i, j = sorted(random.sample(range(len(customers_only)), 2))
    customers_only[i], customers_only[j] = customers_only[j], customers_only[i]
    return [0] + customers_only + [0]


def two_opt_neighbor(route: List[int]) -> List[int]:
    """2-opt 邻域：反转一段路径（不包含仓库）"""
    if len(route) <= 4:
        return route[:]
    new_route = route[:]
    customers_only = new_route[1:-1]
    i = random.randint(0, len(customers_only) - 2)
    j = random.randint(i + 1, len(customers_only) - 1)
    customers_only[i:j + 1] = reversed(customers_only[i:j + 1])
    return [0] + customers_only + [0]


def insertion_neighbor(route: List[int]) -> List[int]:
    """插入邻域：将一个客户插入到另一个位置"""
    if len(route) <= 4:
        return route[:]
    new_route = route[:]
    customers_only = new_route[1:-1]
    i = random.randint(0, len(customers_only) - 1)
    customer = customers_only.pop(i)
    j = random.randint(0, len(customers_only))
    customers_only.insert(j, customer)
    return [0] + customers_only + [0]


def generate_neighbor(route: List[int]) -> List[int]:
    """随机选择一种邻域操作生成邻居解"""
    move_type = random.choice(['swap', 'two_opt', 'insertion'])
    if move_type == 'swap':
        return swap_neighbor(route)
    elif move_type == 'two_opt':
        return two_opt_neighbor(route)
    else:
        return insertion_neighbor(route)


def improve_route_with_local_search(route: List[int], customers: List[Dict],
                                    distance_weight: float = 0.9,
                                    time_penalty_weight: float = 0.1,
                                    num_iterations: int = 5000,
                                    initial_temperature: float = 1000.0,
                                    cooling_rate: float = 0.995) -> Dict:
    """
    使用简单模拟退火对 OR-Tools 求得的解做二次优化，目标是混合惩罚
    对于大规模问题（>50个客户），增加迭代次数
    """
    num_customers = len([c for c in customers if c['CUST_NO'] != 0])
    # 对于大规模问题，增加迭代次数
    if num_customers > 50:
        num_iterations = max(num_iterations, num_customers * 100)  # 至少每个客户100次迭代
    
    current_eval = evaluate_route(route, customers, distance_weight, time_penalty_weight)
    current_route = current_eval['route']
    current_cost = current_eval['mixed_penalty']
    best_route = current_route[:]
    best_cost = current_cost

    temperature = initial_temperature

    for it in range(num_iterations):
        neighbor_route = generate_neighbor(current_route)
        neighbor_eval = evaluate_route(neighbor_route, customers, distance_weight, time_penalty_weight)
        neighbor_cost = neighbor_eval['mixed_penalty']

        if neighbor_cost < current_cost:
            accept = True
        else:
            delta = neighbor_cost - current_cost
            accept = random.random() < math.exp(-delta / max(temperature, 1e-9))

        if accept:
            current_route = neighbor_route
            current_cost = neighbor_cost

            if neighbor_cost < best_cost:
                best_route = neighbor_route[:]
                best_cost = neighbor_cost

        temperature *= cooling_rate
        
        # 对于大规模问题，每1000次迭代输出一次进度
        if num_customers > 50 and (it + 1) % 1000 == 0:
            print(f"  本地搜索进度: {it + 1}/{num_iterations}, 当前混合惩罚: {current_cost:.2f}, 最优混合惩罚: {best_cost:.2f}")

    # 最终返回最优解的评估结果
    return evaluate_route(best_route, customers, distance_weight, time_penalty_weight)

def create_distance_matrix(customers: List[Dict]) -> List[List[int]]:
    """创建距离矩阵（整数，单位：米或厘米）"""
    num_customers = len(customers)
    distance_matrix = [[0] * num_customers for _ in range(num_customers)]
    
    for i in range(num_customers):
        for j in range(num_customers):
            if i != j:
                dist = calculate_distance(customers[i], customers[j])
                # 转换为整数（乘以1000，保留3位小数精度）
                distance_matrix[i][j] = int(dist * 1000)
    
    return distance_matrix

def create_time_matrix(customers: List[Dict]) -> List[List[int]]:
    """创建时间矩阵（整数，单位：秒或毫秒），包括旅行时间和服务时间"""
    num_customers = len(customers)
    time_matrix = [[0] * num_customers for _ in range(num_customers)]
    
    for i in range(num_customers):
        for j in range(num_customers):
            if i != j:
                travel_time = calculate_distance(customers[i], customers[j])
                # 添加服务时间（从节点i出发时的服务时间）
                service_time = customers[i].get('SERVICE_TIME', 0)
                total_time = travel_time + service_time
                # 转换为整数（乘以1000，保留3位小数精度）
                time_matrix[i][j] = int(total_time * 1000)
    
    return time_matrix

def solve_with_ortools(customers: List[Dict],
                      distance_weight: float = 0.9,
                      time_penalty_weight: float = 0.1,
                      first_solution_strategy: str = 'PATH_CHEAPEST_ARC',
                      local_search_metaheuristic: str = 'GUIDED_LOCAL_SEARCH',
                      time_limit_seconds: int = 30) -> Dict:
    """
    使用OR-Tools解决TSP问题
    
    Args:
        customers: 客户信息列表
        distance_weight: 距离权重（默认0.9）
        time_penalty_weight: 时间惩罚权重（默认0.1）
        first_solution_strategy: 初始解策略
        local_search_metaheuristic: 局部搜索元启发式
        time_limit_seconds: 时间限制（秒）
    
    Returns:
        最优解决方案
    """
    num_customers = len(customers)
    depot = 0  # 仓库索引
    
    # 创建距离矩阵和时间矩阵
    distance_matrix = create_distance_matrix(customers)
    time_matrix = create_time_matrix(customers)
    
    # 创建路由索引管理器
    manager = pywrapcp.RoutingIndexManager(num_customers, 1, depot)
    
    # 创建路由模型
    routing = pywrapcp.RoutingModel(manager)
    
    # 定义混合惩罚回调函数（优化目标是混合惩罚）
    # 改进：使用更准确的时间惩罚估算，考虑累积时间
    def mixed_penalty_callback(from_index, to_index):
        """返回两个节点之间的混合惩罚（距离 + 时间惩罚）"""
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        
        # 距离成本
        distance = distance_matrix[from_node][to_node]
        
        # 改进的时间惩罚估算：考虑累积时间和服务时间
        if to_node < len(customers):
            customer = customers[to_node]
            from_customer = customers[from_node] if from_node < len(customers) else customers[0]
            
            # 改进的估算：使用更保守的方法
            # 1. 如果from_node是仓库，基础时间为0
            # 2. 否则，使用from_node的READY_TIME作为保守估计（假设已经等待到READY_TIME）
            if from_node == 0:
                base_time = 0
            else:
                # 使用from_node的READY_TIME作为保守估计
                base_time = int(from_customer.get('READY_TIME', 0) * 1000)
            
            # 2. 加上from_node的服务时间
            service_time = int(from_customer.get('SERVICE_TIME', 0) * 1000)
            
            # 3. 加上旅行时间
            # 估算到达时间 = 基础时间 + 服务时间 + 旅行时间
            estimated_arrival = (base_time + service_time + distance) / 1000.0
            
            # 4. 对于大规模问题，使用更保守的估算（增加一个安全边际）
            if num_customers > 50:
                # 假设路径中已经访问了一些节点，增加一个平均累积时间估算
                # 使用to_node的READY_TIME作为参考，如果估算时间小于READY_TIME，则使用READY_TIME
                estimated_arrival = max(estimated_arrival, customer.get('READY_TIME', 0) * 0.5)
            
            time_penalty = calculate_time_penalty(
                estimated_arrival,
                customer.get('DUE_DATE', float('inf')),
                customer.get('READY_TIME', 0)
            )
            # 转换为整数（乘以1000）
            time_penalty_int = int(time_penalty * 1000)
        else:
            time_penalty_int = 0
        
        # 混合惩罚 = distance_weight * 距离 + time_penalty_weight * 时间惩罚
        mixed_penalty = int(distance_weight * distance + time_penalty_weight * time_penalty_int)
        
        return mixed_penalty
    
    transit_callback_index = routing.RegisterTransitCallback(mixed_penalty_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # 软时间窗口：不在OR-Tools中设置硬约束
    # 优化目标是混合惩罚（距离 + 时间惩罚），时间窗口惩罚在回调函数中估算
    # 这样可以避免硬约束导致的求解卡顿，同时实现软时间窗口效果
    
    # 设置初始解策略
    strategy_map = {
        'PATH_CHEAPEST_ARC': routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
        'PATH_MOST_CONSTRAINED_ARC': routing_enums_pb2.FirstSolutionStrategy.PATH_MOST_CONSTRAINED_ARC,
        'CHRISTOFIDES': routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES,
        'SAVINGS': routing_enums_pb2.FirstSolutionStrategy.SAVINGS,
        'SWEEP': routing_enums_pb2.FirstSolutionStrategy.SWEEP,
        'ALL_UNPERFORMED': routing_enums_pb2.FirstSolutionStrategy.ALL_UNPERFORMED,
        'BEST_INSERTION': routing_enums_pb2.FirstSolutionStrategy.BEST_INSERTION,
        'PARALLEL_CHEAPEST_INSERTION': routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION,
        'LOCAL_CHEAPEST_INSERTION': routing_enums_pb2.FirstSolutionStrategy.LOCAL_CHEAPEST_INSERTION,
        'GLOBAL_CHEAPEST_ARC': routing_enums_pb2.FirstSolutionStrategy.GLOBAL_CHEAPEST_ARC,
        'LOCAL_CHEAPEST_ARC': routing_enums_pb2.FirstSolutionStrategy.LOCAL_CHEAPEST_ARC,
        'FIRST_UNBOUND_MIN_VALUE': routing_enums_pb2.FirstSolutionStrategy.FIRST_UNBOUND_MIN_VALUE,
    }
    
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = strategy_map.get(
        first_solution_strategy,
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    
    # 设置局部搜索元启发式
    metaheuristic_map = {
        'GUIDED_LOCAL_SEARCH': routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
        'TABU_SEARCH': routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH,
        'SIMULATED_ANNEALING': routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
        'AUTOMATIC': routing_enums_pb2.LocalSearchMetaheuristic.AUTOMATIC,
    }
    
    search_parameters.local_search_metaheuristic = metaheuristic_map.get(
        local_search_metaheuristic,
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    
    # 设置时间限制
    search_parameters.time_limit.seconds = time_limit_seconds
    
    # 求解
    print(f"使用OR-Tools求解（初始解策略: {first_solution_strategy}, "
          f"局部搜索: {local_search_metaheuristic}, 时间限制: {time_limit_seconds}秒）...")
    
    solution = routing.SolveWithParameters(search_parameters)
    
    if solution:
        # 提取路径
        route = []
        index = routing.Start(0)
        
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route.append(node)
            index = solution.Value(routing.NextVar(index))
        
        # 检查路径是否有效
        if len(route) <= 1:
            print("警告: OR-Tools返回的路径为空或只有仓库节点")
            return generate_greedy_solution(customers, distance_weight, time_penalty_weight)
        
        # 确保路径以仓库开始和结束
        if route[0] != depot:
            route.insert(0, depot)
        if route[-1] != depot:
            route.append(depot)
        
        # 评估解（先用OR-Tools结果，再用本地搜索优化混合惩罚）
        eval_result = evaluate_route(
            route, customers,
            distance_weight, time_penalty_weight
        )
        print(f"OR-Tools初始解: mixed_penalty={eval_result['mixed_penalty']:.2f}, "
              f"total_distance={eval_result['total_distance']:.2f}")

        # 根据问题规模调整本地搜索迭代次数
        num_customers = len([c for c in customers if c['CUST_NO'] != 0])
        local_search_iterations = 5000 if num_customers <= 50 else max(10000, num_customers * 100)
        
        improved_result = improve_route_with_local_search(
            eval_result['route'],
            customers,
            distance_weight,
            time_penalty_weight,
            num_iterations=local_search_iterations,
            initial_temperature=1000.0,
            cooling_rate=0.995
        )

        print(f"OR-Tools+本地搜索改进后: mixed_penalty={improved_result['mixed_penalty']:.2f}, "
              f"total_distance={improved_result['total_distance']:.2f}")
        print(f"OR-Tools找到解，路径长度: {len(improved_result['route'])}, 客户数量: {improved_result['customer_count']}")
        
        return improved_result
    else:
        print("警告: OR-Tools未能找到可行解，使用贪心解作为备选")
        # 返回一个简单的贪心解
        return generate_greedy_solution(customers, distance_weight, time_penalty_weight)

def generate_greedy_solution(customers: List[Dict],
                             distance_weight: float,
                             time_penalty_weight: float) -> Dict:
    """生成基于混合惩罚的贪心解作为备选"""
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
    
    return evaluate_route(route, customers, distance_weight, time_penalty_weight)

def process_instance_ortools(instance_data: Dict,
                             distance_weight: float = 0.9,
                             time_penalty_weight: float = 0.1,
                             first_solution_strategy: str = 'PATH_CHEAPEST_ARC',
                             local_search_metaheuristic: str = 'GUIDED_LOCAL_SEARCH',
                             time_limit_seconds: int = 30) -> Dict:
    """使用OR-Tools处理单个实例"""
    customers = instance_data['customers']
    example_name = instance_data['example_name']
    
    print(f"\n正在使用OR-Tools局部搜索算法处理实例: {example_name}")
    print(f"客户总数: {len(customers)} (包含仓库)")
    
    solution = solve_with_ortools(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_penalty_weight,
        first_solution_strategy=first_solution_strategy,
        local_search_metaheuristic=local_search_metaheuristic,
        time_limit_seconds=time_limit_seconds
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

def process_all_instances_ortools(input_file: str,
                                  distance_weight: float = 0.9,
                                  time_penalty_weight: float = 0.1,
                                  first_solution_strategy: str = 'PATH_CHEAPEST_ARC',
                                  local_search_metaheuristic: str = 'GUIDED_LOCAL_SEARCH',
                                  time_limit_seconds: int = 30):
    """使用OR-Tools处理所有实例"""
    with open(input_file, 'r', encoding='utf-8') as f:
        instances = json.load(f)
    
    solutions = []
    valid_solutions = []
    
    for instance in instances:
        result = process_instance_ortools(
            instance, distance_weight, time_penalty_weight,
            first_solution_strategy, local_search_metaheuristic,
            time_limit_seconds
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
    first_solution_strategy = 'PATH_CHEAPEST_ARC'  # 初始解策略
    local_search_metaheuristic = 'GUIDED_LOCAL_SEARCH'  # 局部搜索元启发式
    time_limit_seconds = 300  # 时间限制（秒）
    
    # 处理所有实例
    process_all_instances_ortools(
        input_file, distance_weight, time_penalty_weight,
        first_solution_strategy, local_search_metaheuristic,
        time_limit_seconds
    )
