import json
import math
import random
from typing import List, Dict, Tuple


def calculate_distance(customer_i: Dict, customer_j: Dict) -> float:
    """计算两个客户之间的欧几里得距离"""
    x1, y1 = customer_i['XCOORD'], customer_i['YCOORD']
    x2, y2 = customer_j['XCOORD'], customer_j['YCOORD']
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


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
    delay = max(0, arrival_time - due_date)      # 延误时间
    return waiting + delay


def evaluate_route(route: List[int], customers: List[Dict],
                   distance_weight: float = 0.9,
                   time_penalty_weight: float = 0.1) -> Dict:
    """
    评估路径的质量（与 m2-genetic_algorithm.py 保持一致）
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

    avg_distance = total_distance / customer_count if customer_count > 0 else 0.0
    avg_waiting_time = total_waiting_time / customer_count if customer_count > 0 else 0.0
    avg_delay_time = total_delay_time / customer_count if customer_count > 0 else 0.0

    mixed_penalty = distance_weight * total_distance + \
        time_penalty_weight * (total_waiting_time + total_delay_time)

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
    return [0] + unvisited + [0]


def generate_initial_solution(customers: List[Dict],
                              distance_weight: float = 0.9,
                              time_penalty_weight: float = 0.1) -> List[int]:
    """
    生成初始解（基于混合惩罚的贪心，与 GA 一致）
    """
    customer_dict = {c['CUST_NO']: c for c in customers}
    unvisited = [c['CUST_NO'] for c in customers if c['CUST_NO'] != 0]
    route = [0]
    current = 0
    current_time = 0.0

    while unvisited:
        best_customer = None
        best_cost = float('inf')

        for candidate in unvisited:
            distance = calculate_distance(customer_dict[current], customer_dict[candidate])
            arrival_time = current_time + distance
            time_penalty = calculate_time_penalty(
                arrival_time,
                customer_dict[candidate]['DUE_DATE'],
                customer_dict[candidate]['READY_TIME']
            )
            cost = distance_weight * distance + time_penalty_weight * time_penalty
            if cost < best_cost:
                best_cost = cost
                best_customer = candidate

        if best_customer is not None:
            route.append(best_customer)
            unvisited.remove(best_customer)

            distance = calculate_distance(customer_dict[current], customer_dict[best_customer])
            arrival_time = current_time + distance
            service_start_time = max(arrival_time, customer_dict[best_customer]['READY_TIME'])
            current_time = service_start_time + customer_dict[best_customer].get('SERVICE_TIME', 0)
            current = best_customer
        else:
            # 兜底：最近邻
            nearest = min(
                unvisited,
                key=lambda x: calculate_distance(customer_dict[current], customer_dict[x])
            )
            route.append(nearest)
            unvisited.remove(nearest)

            distance = calculate_distance(customer_dict[current], customer_dict[nearest])
            arrival_time = current_time + distance
            service_start_time = max(arrival_time, customer_dict[nearest]['READY_TIME'])
            current_time = service_start_time + customer_dict[nearest].get('SERVICE_TIME', 0)
            current = nearest

    route.append(0)
    return route


# ==================== 邻域生成 ====================

def swap_neighbor(route: List[int]) -> List[int]:
    """交换邻域：随机交换两个客户位置（不包含起终点仓库）"""
    if len(route) <= 3:
        return route[:]
    new_route = route[:]
    customers_only = new_route[1:-1]
    if len(customers_only) < 2:
        return new_route
    i, j = random.sample(range(len(customers_only)), 2)
    customers_only[i], customers_only[j] = customers_only[j], customers_only[i]
    return [0] + customers_only + [0]


def two_opt_neighbor(route: List[int]) -> List[int]:
    """2-opt 邻域：反转一段路径（不包含起终点仓库）"""
    if len(route) <= 4:
        return route[:]
    new_route = route[:]
    customers_only = new_route[1:-1]
    i = random.randint(0, len(customers_only) - 2)
    j = random.randint(i + 1, len(customers_only) - 1)
    customers_only[i:j + 1] = reversed(customers_only[i:j + 1])
    return [0] + customers_only + [0]


def insertion_neighbor(route: List[int]) -> List[int]:
    """插入邻域：将一个客户移动到另一个位置"""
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


# ==================== 模拟退火主类 ====================

class SimulatedAnnealing:
    def __init__(self, customers: List[Dict],
                 distance_weight: float = 0.9,
                 time_penalty_weight: float = 0.1,
                 num_iterations: int = 10000,
                 initial_temperature: float = 1000.0,
                 cooling_rate: float = 0.995):
        self.customers = customers
        self.distance_weight = distance_weight
        self.time_penalty_weight = time_penalty_weight
        self.num_iterations = num_iterations
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate

        self.current_route: List[int] = []
        self.current_cost: float = float('inf')
        self.best_route: List[int] = []
        self.best_cost: float = float('inf')

    def accept(self, new_cost: float, temperature: float) -> bool:
        """模拟退火接受准则"""
        if new_cost < self.current_cost:
            return True
        delta = new_cost - self.current_cost
        return random.random() < math.exp(-delta / temperature)

    def solve(self) -> Dict:
        """运行模拟退火算法"""
        # 初始解使用基于混合惩罚的贪心
        initial_route = generate_initial_solution(
            self.customers,
            self.distance_weight,
            self.time_penalty_weight
        )

        initial_eval = evaluate_route(
            initial_route,
            self.customers,
            self.distance_weight,
            self.time_penalty_weight
        )

        self.current_route = initial_route
        self.current_cost = initial_eval['mixed_penalty']
        self.best_route = initial_route[:]
        self.best_cost = self.current_cost

        print(f"初始解混合惩罚: {self.best_cost:.2f}")

        temperature = self.initial_temperature

        for it in range(self.num_iterations):
            neighbor_route = generate_neighbor(self.current_route)
            neighbor_eval = evaluate_route(
                neighbor_route,
                self.customers,
                self.distance_weight,
                self.time_penalty_weight
            )
            neighbor_cost = neighbor_eval['mixed_penalty']

            if self.accept(neighbor_cost, temperature):
                self.current_route = neighbor_route
                self.current_cost = neighbor_cost

                if neighbor_cost < self.best_cost:
                    self.best_route = neighbor_route[:]
                    self.best_cost = neighbor_cost

            temperature *= self.cooling_rate

            if (it + 1) % 500 == 0 or it == 0:
                print(f"  迭代 {it + 1}/{self.num_iterations}, "
                      f"当前混合惩罚: {self.current_cost:.2f}, "
                      f"最优混合惩罚: {self.best_cost:.2f}, "
                      f"温度: {temperature:.2f}")

        # 返回最优解的完整评估
        final_eval = evaluate_route(
            self.best_route,
            self.customers,
            self.distance_weight,
            self.time_penalty_weight
        )
        return final_eval


# ==================== 实例处理函数 ====================

def process_instance_simulated_annealing(instance_data: Dict,
                                         distance_weight: float = 0.9,
                                         time_penalty_weight: float = 0.1,
                                         num_iterations: int = 10000,
                                         initial_temperature: float = 1000.0,
                                         cooling_rate: float = 0.995) -> Dict:
    """使用模拟退火算法处理单个实例"""
    customers = instance_data['customers']
    example_name = instance_data['example_name']

    print(f"\n正在使用模拟退火算法处理实例: {example_name}")
    print(f"客户总数: {len(customers)} (包含仓库)")

    sa = SimulatedAnnealing(
        customers,
        distance_weight=distance_weight,
        time_penalty_weight=time_penalty_weight,
        num_iterations=num_iterations,
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate
    )

    solution = sa.solve()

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


def process_all_instances_simulated_annealing(input_file: str,
                                              distance_weight: float = 0.9,
                                              time_penalty_weight: float = 0.1,
                                              num_iterations: int = 10000,
                                              initial_temperature: float = 1000.0,
                                              cooling_rate: float = 0.995):
    """使用模拟退火算法处理所有实例"""
    with open(input_file, 'r', encoding='utf-8') as f:
        instances = json.load(f)

    solutions = []
    valid_solutions = []

    for instance in instances:
        result = process_instance_simulated_annealing(
            instance,
            distance_weight,
            time_penalty_weight,
            num_iterations,
            initial_temperature,
            cooling_rate
        )
        solutions.append(result)

        if result.get('solution'):
            valid_solutions.append(result['solution'])

    # 计算平均统计信息（每个实例的总值的平均值）
    if valid_solutions:
        n = len(valid_solutions)
        avg_total_distance = sum(s.get('total_distance', 0) for s in valid_solutions) / n
        avg_total_waiting_time = sum(s.get('total_waiting_time', 0) for s in valid_solutions) / n
        avg_total_delay_time = sum(s.get('total_delay_time', 0) for s in valid_solutions) / n
        avg_mixed_penalty = sum(s.get('mixed_penalty', 0) for s in valid_solutions) / n
        avg_customer_count = sum(s.get('customer_count', 0) for s in valid_solutions) / n

        print(f"\n{'=' * 60}")
        print(f"所有实例的平均统计信息（共 {n} 个有效实例）")
        print(f"{'=' * 60}")
        print(f"平均total_distance: {round(avg_total_distance, 2)}")
        print(f"平均total_waiting_time: {round(avg_total_waiting_time, 2)}")
        print(f"平均total_delay_time: {round(avg_total_delay_time, 2)}")
        print(f"平均mixed_penalty: {round(avg_mixed_penalty, 2)}")
        print(f"平均customer_count: {round(avg_customer_count, 2)}")
        print(f"{'=' * 60}\n")

    return solutions


if __name__ == "__main__":
    # input_file = "/home/yuhao/project/tsp/dataset/SolomonTSPTW/solomon_rc.json"
    input_file = "/home/yuhao/project/tsp/dataset/Dumas/dumas.json"

    # 参数设置（与其他算法风格一致）
    distance_weight = 0.9
    time_penalty_weight = 0.1
    num_iterations = 50000
    initial_temperature = 1000.0
    cooling_rate = 0.995

    process_all_instances_simulated_annealing(
        input_file,
        distance_weight,
        time_penalty_weight,
        num_iterations,
        initial_temperature,
        cooling_rate
    )

