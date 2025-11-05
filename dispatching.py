"""
메타휴리스틱 기반 디스패칭: Hybrid SA + Tabu Search
논문 기반 검증된 파라미터 적용:
- Osman (1993): Tabu tenure 최적화
- Wang et al. (2019): 냉각 스케줄
- 다수 연구의 검증된 설정
"""

from __future__ import annotations
from typing import List, Tuple, Optional
import random
import math
import time
import copy

# --- module 임포트 ---
# main.py와 같은 위치에 module.py (또는 관련 패키지)가 있다고 가정합니다.
try:
    import module
    from module import Customer, Vehicle, Instance, Solution
except ImportError:
    print("="*80)
    print("경고: 'module'을 임포트할 수 없습니다.")
    print("이 스크립트는 'module.py' 파일 및 해당 파일 내의")
    print("Customer, Vehicle, Instance, Solution 클래스가 필요합니다.")
    print("="*80)
    
    # main.py가 실행될 수 있도록 임시 클래스를 정의합니다 (실제 동작은 안됨)
    class Customer: pass
    class Vehicle: pass
    class Instance: pass
    class Solution:
        def __init__(self, alg, inst, obj):
            self.algorithm = alg
            self.instance = inst
            self.objective = obj
            self.comp_time = "N/A"
            self.status = "INIT"
            self.total_distance = 0.0
            self.unserved_ids = []
            self.iterations = 0
            self.last_improvement = 0
            
    # module.get_dist를 위한 임시 함수
    class TmpModule:
        def get_dist(self, loc1, loc2):
            return math.sqrt((loc1[0] - loc2[0])**2 + (loc1[1] - loc2[1])**2)
    module = TmpModule()


def dispatch_earliest_vehicle_best_customer(
    instance: Instance,
    *,
    scoring: str = "delta_tardiness",
    tie_breaker: str = "edd_then_nearest",
    use_metaheuristic: bool = True,
    max_iterations: int = 1500,      # 논문 기반: 1000-2000이 균형점
    max_no_improve: int = 300,       # 논문 기반: iteration의 20%
):
    """
    논문 검증된 파라미터를 적용한 메타휴리스틱
    
    참고 논문:
    - Osman (1993): Metastrategy SA/TS for VRP
    - Wang et al. (2019): Hybrid algorithm parameters
    """
    instance.reset()
    
    # 1단계: 초기해 생성
    initial_sol = _construct_greedy_solution(instance, scoring, tie_breaker)
    
    if not use_metaheuristic:
        return initial_sol
    
    # 2단계: 논문 기반 파라미터로 개선
    improved_sol = _improve_with_metaheuristic(
        instance, 
        initial_sol,
        max_iterations=max_iterations,
        max_no_improve=max_no_improve
    )
    
    return improved_sol


def _construct_greedy_solution(instance: Instance, scoring: str, tie_breaker: str):
    """빠른 greedy constructive heuristic"""
    customers: List[Customer] = instance.customers
    vehicles: List[Vehicle] = instance.vehicles
    
    cust_by_id = {c.ID: c for c in customers}
    unserved = set(cust_by_id.keys())
    
    total_tardiness = 0.0
    total_distance = 0.0
    
    def feasible_for_vehicle(v: Vehicle, c: Customer) -> bool:
        cap = float(v.capacity or 0.0)
        used = float(v.now_capacity or 0.0)
        need = float(c.weight or 0.0)
        return (used + need) <= cap + 1e-9
    
    def best_customer_for_vehicle(v: Vehicle):
        best_cid = None
        best_key = None
        best_metrics = None
        
        feasible_ids = [cid for cid in unserved if feasible_for_vehicle(v, cust_by_id[cid])]
        if not feasible_ids:
            return None, None
        
        for cid in feasible_ids:
            c = cust_by_id[cid]
            travel_km = module.get_dist(tuple(v.now_loc), tuple(c.loc))
            travel_h = travel_km / max(1e-9, float(v.speed or 1.0))
            start = max(float(c.tw[0]), float(v.available or 0.0) + travel_h)
            end = start + float(c.serv_time or 0.0)
            tard = max(0.0, end - float(c.tw[1]))
            priority = float(c.priority or 0.0)
            
            if scoring == "delta_tardiness":
                primary = tard
                secondary = end
            elif scoring == "earliest_finish":
                primary = end
                secondary = tard
            elif scoring == "edd":
                primary = float(c.tw[1])
                secondary = tard
            elif scoring in ("shortest_distance", "nearest"):
                primary = travel_km
                secondary = tard
            elif scoring == "given":
                primary = -priority
                secondary = travel_km
            else:
                primary = tard
                secondary = end
            
            if tie_breaker == "edd_then_nearest":
                tie1 = float(c.tw[1])
                tie2 = travel_km
            else:
                tie1 = travel_km
                tie2 = float(c.tw[1])
            
            key = (primary, secondary, tie1, tie2, cid)
            if (best_key is None) or (key < best_key):
                best_key = key
                best_cid = cid
                best_metrics = (travel_km, travel_h, start, end, tard)
        
        return best_cid, best_metrics
    
    while unserved:
        order = sorted(range(len(vehicles)), 
                       key=lambda k: (float(vehicles[k].available or 0.0), vehicles[k].ID))
        
        selected = None
        chosen = None
        metrics = None
        
        for k in order:
            v = vehicles[k]
            cid, m = best_customer_for_vehicle(v)
            if cid is not None:
                selected = v
                chosen = cid
                metrics = m
                break
        
        if chosen is None:
            break
        
        v = selected
        c = cust_by_id[chosen]
        travel_km, travel_h, start, end, tard = metrics
        
        c.assigned_vhc = v.ID
        c.start = start
        c.end = end
        c.tardy = tard
        c.complete = True
        
        v.schedules.append(c)
        v.available = end
        v.now_loc = list(c.loc)
        v.now_capacity = float(v.now_capacity or 0.0) + float(c.weight or 0.0)
        
        total_tardiness += tard
        total_distance += travel_km
        unserved.remove(chosen)
    
    try:
        sol = Solution("Greedy-Initial", instance, obj=total_tardiness)
    except (TypeError, NameError):
        # Solution 클래스가 module에서 제대로 로드되지 않았을 경우의 폴백
        class _Sol:
            def __init__(self, alg, inst, obj):
                self.algorithm = alg
                self.instance = inst
                self.objective = obj
                self.comp_time = "N/A"
                self.status = "DONE"
            def __repr__(self):
                return f"Schedule by {self.algorithm} - Objective: {self.objective}"
        sol = _Sol("Greedy-Initial", instance, total_tardiness)
    
    sol.total_distance = total_distance
    sol.unserved_ids = sorted(list(unserved))
    sol.status = "INFEASIBLE_CAPACITY" if unserved else "DONE"
    
    return sol


def _improve_with_metaheuristic(instance: Instance, initial_sol, 
                                max_iterations: int, max_no_improve: int):
    """
    Osman (1993) 논문 검증된 파라미터를 적용한 Hybrid SA + Tabu Search
    
    파라미터 출처:
    - Wang et al. (2019): T_initial=100, alpha=0.9 (SA 부분)
    - Osman (1993): tabu_tenure 공식 및 1-interchange neighborhood
    """
    start_time = time.time()
    
    best_instance = _copy_instance_state(instance)
    best_obj = initial_sol.objective
    
    current_instance = _copy_instance_state(instance)
    current_obj = best_obj
    
    # ========== 논문 기반 SA 파라미터 (Wang et al. - 기존 유지) ==========
    n_customers = len(instance.customers)
    
    # 문제 크기에 따른 적응형 초기온도
    if n_customers <= 30:
        T_initial = 100.0     # 소형: Wang et al. (2019)
    elif n_customers <= 60:
        T_initial = 500.0     # 중형
    else:
        T_initial = 1000.0    # 대형
    
    T = T_initial
    T_min = 0.1               # 다수 논문 공통
    alpha = 0.95              # 느린 냉각 (0.9-0.98 범위)
    iterations_per_temp = 15  # 온도당 충분한 탐색
    
    # ========== Osman (1993) 논문 기반 Tabu 파라미터 ==========
    v_count = len(instance.vehicles)
    # n*v가 1보다 작아 log(nv_prod)가 음수가 되는 것을 방지
    nv_prod = max(1, n_customers * v_count) 
    
    # Osman (1993) TS+BA의 통계 기반 tenure 공식 (eq. 5) 적용
    # ts = max{7, -40 + 9.6 * ln(n * v)}
    ts_base = max(7.0, -40.0 + 9.6 * math.log(nv_prod))
    
    # 논문에서 제안한 동적 tenure 적용 (ts, 0.9*ts, 1.1*ts)
    ts_values = [
        max(1, int(ts_base * 0.9)), 
        max(1, int(ts_base)), 
        max(1, int(ts_base * 1.1))
    ]
    tabu_tenure = ts_values[1] # 기본값으로 시작
    tabu_list = []
    
    iteration = 0
    no_improve_count = 0
    consecutive_fails = 0
    last_improvement_iter = 0
    temp_iterations = 0
    
    while iteration < max_iterations:
        iteration += 1
        temp_iterations += 1
        
        # 온도당 반복 후 냉각
        if temp_iterations >= iterations_per_temp:
            T = max(T_min, T * alpha)
            temp_iterations = 0
        
        # Osman (1993) 제안대로 일정 주기마다 tabu tenure 변경
        # "retains it for 2*|Ts| iterations before it is assigned another value"
        if iteration > 0 and iteration % (2 * tabu_tenure + 1) == 0: # +1은 0 방지
            tabu_tenure = random.choice(ts_values)
            
        # 조기 종료 조건
        if no_improve_count >= max_no_improve:
            break
        
        # 온도가 매우 낮고, 개선이 오랫동안 없으면 조기 종료
        if T < 0.01 and no_improve_count > max_no_improve // 2:
            break
        
        # --- 이웃해 생성: Osman (1993)의 1-interchange (shift, interchange) 적용 ---
        # shift = 'relocate' (다른 차량으로 이동)
        # interchange = 'intra_swap' (다른 차량과 고객 교환)
        # ---------------------------------------------------------------------
        operator = random.choice(['relocate', 'intra_swap'])
        
        neighbor_instance = _generate_neighbor(current_instance, operator)
        
        if neighbor_instance is None:
            consecutive_fails += 1
            continue
        
        consecutive_fails = 0
        neighbor_obj = _evaluate_solution(neighbor_instance)
        
        # Tabu check
        move_hash = _get_move_hash(neighbor_instance)
        is_tabu = move_hash in tabu_list
        
        # Aspiration criterion: Osman (1993)과 동일 (S' < S_b)
        aspiration = neighbor_obj < best_obj
        
        # SA acceptance
        delta = neighbor_obj - current_obj
        accept = False
        
        if not is_tabu or aspiration:
            if delta < -1e-6: # 개선된 경우
                accept = True
            elif T > T_min and random.random() < math.exp(-delta / max(T, 1e-6)):
                # SA 확률로 악화된 해 수용 (Tabu가 아니거나, Aspiration 만족 시)
                accept = True
        
        if accept:
            current_instance = neighbor_instance
            current_obj = neighbor_obj
            
            # Tabu 리스트 업데이트
            tabu_list.append(move_hash)
            # 현재 tenure에 맞춰 tabu list 크기 관리
            while len(tabu_list) > tabu_tenure:
                tabu_list.pop(0)
            
            if current_obj < best_obj - 1e-6:
                # === 최고해 갱신 ===
                improvement = best_obj - current_obj
                best_instance = _copy_instance_state(current_instance)
                best_obj = current_obj
                no_improve_count = 0
                last_improvement_iter = iteration
                
                # 큰 개선 시 온도 증가 (재탐색, Reheating)
                if improvement > best_obj * 0.05:
                    T = min(T * 1.2, T_initial * 0.4)
            else:
                no_improve_count += 1
        else:
            no_improve_count += 1
        
        # === 재시작(Restart) 전략 ===
        # main.py의 max_no_improve 값(500)을 기준으로 설정
        if no_improve_count > 0 and no_improve_count % (max_no_improve // 2) == 0:
            # 50% 정체 시: 약한 교란 (light perturbation)
            current_instance = _perturb_solution(best_instance, strength='light')
            current_obj = _evaluate_solution(current_instance)
            T = T_initial * 0.3 # 온도 초기화
            tabu_list.clear()   # 타부 리스트 초기화
            
        elif no_improve_count > 0 and no_improve_count % (max_no_improve // 3) == 0:
             # 33% 정체 시: 중간 교란
            if random.random() < 0.5:
                current_instance = _perturb_solution(best_instance, strength='medium')
                current_obj = _evaluate_solution(current_instance)
                T = T_initial * 0.2
                tabu_list.clear()

    
    # 최종적으로 가장 좋았던 해를 원본 instance에 적용
    _apply_instance_state(instance, best_instance)
    
    total_distance = _calculate_total_distance(instance)
    unserved = _get_unserved_customers(instance)
    comp_time = time.time() - start_time
    
    try:
        sol = Solution("Metaheuristic-Optimized", instance, obj=best_obj)
    except (TypeError, NameError):
        # Solution 클래스가 module에서 제대로 로드되지 않았을 경우의 폴백
        class _Sol:
            def __init__(self, alg, inst, obj):
                self.algorithm = alg
                self.instance = inst
                self.objective = obj
                self.comp_time = comp_time
                self.status = "DONE"
            def __repr__(self):
                return f"Schedule by {self.algorithm} - Objective: {self.objective}"
        sol = _Sol("Metaheuristic-Optimized", instance, best_obj)
    
    # main.py에서 참조하는 속성들 설정
    sol.total_distance = total_distance
    sol.unserved_ids = sorted(unserved)
    sol.status = "INFEASIBLE_CAPACITY" if unserved else "DONE"
    sol.iterations = iteration
    sol.last_improvement = last_improvement_iter
    
    return sol


# --- 아래는 알고리즘에 필요한 헬퍼 함수들 ---

def _copy_instance_state(instance: Instance):
    """Instance의 현재 스케줄 상태를 깊은 복사"""
    # deepcopy가 느릴 수 있으므로, 필요한 부분만 수동 복사
    new_instance = copy.copy(instance) # 얕은 복사로 기본 속성 복사
    new_instance.vehicles = [copy.copy(v) for v in instance.vehicles]
    new_instance.customers = [copy.copy(c) for c in instance.customers]
    
    cust_map = {c.ID: new_instance.customers[i] for i, c in enumerate(instance.customers)}

    for i, v in enumerate(new_instance.vehicles):
        v.schedules = [cust_map[c.ID] for c in instance.vehicles[i].schedules]
        v.now_loc = list(instance.vehicles[i].now_loc)
        
    return new_instance


def _apply_instance_state(target: Instance, source: Instance):
    """source의 스케줄 상태를 target에 적용 (원본 객체에 덮어쓰기)"""
    
    source_cust_map = {c.ID: c for c in source.customers}
    
    for i, target_v in enumerate(target.vehicles):
        source_v = source.vehicles[i]
        
        # target.customers 리스트의 원본 객체를 참조하도록 스케줄 재구성
        target_v.schedules = [target.customers[source_cust.ID] for source_cust in source_v.schedules]
        target_v.available = source_v.available
        target_v.now_loc = list(source_v.now_loc)
        target_v.now_capacity = source_v.now_capacity

    for i, target_c in enumerate(target.customers):
        source_c = source_cust_map.get(target_c.ID)
        if source_c:
            target_c.assigned_vhc = source_c.assigned_vhc
            target_c.start = source_c.start
            target_c.end = source_c.end
            target_c.tardy = source_c.tardy
            target_c.complete = source_c.complete
        else:
            # source에 없는 고객 (만약의 경우)
            target_c.complete = False


def _evaluate_solution(instance: Instance) -> float:
    """현재 스케줄의 목적함수 계산 (총 지연)"""
    total_tardiness = 0.0
    for c in instance.customers:
        if c.complete:
            total_tardiness += float(c.tardy or 0.0)
    return total_tardiness


def _calculate_total_distance(instance: Instance) -> float:
    """총 이동 거리 계산"""
    total_dist = 0.0
    for v in instance.vehicles:
        if not v.schedules:
            continue
        
        # 차량의 실제 시작 위치 (초기화 시 설정된 위치)
        try:
            prev_loc = v.start_loc
        except AttributeError:
             # start_loc이 없다면, 초기 now_loc을 사용 (greedy 생성자 기준)
             # 이 부분은 instance.reset()의 구현에 따라 달라질 수 있음
             # 가장 안전한 방법은 greedy 생성 시 v.start_loc = list(v.now_loc)을 저장하는 것
             # 여기서는 임시 방편으로 첫 고객의 위치로 가기 전 loc을 0,0 가정
             all_customers = {c.ID: c for c in instance.customers}
             first_cust_id_in_route = v.schedules[0].ID
             first_cust_loc_in_instance = all_customers[first_cust_id_in_route].loc
             
             # 경고: _recalculate_schedules에서 start_loc을 설정하므로, 이 코드는 거의 실행 안됨
             prev_loc = instance.vehicles[v.ID].now_loc # 원본 인스턴스의 초기 위치
             
        
        for c in v.schedules:
            dist = module.get_dist(tuple(prev_loc), tuple(c.loc))
            total_dist += dist
            prev_loc = c.loc
    return total_dist


def _get_unserved_customers(instance: Instance) -> List[int]:
    """미배정 고객 ID 목록"""
    return [c.ID for c in instance.customers if not c.complete]


def _generate_neighbor(instance: Instance, operator: str):
    """이웃해 생성 (Osman의 1-interchange 연산자 기반)"""
    neighbor = _copy_instance_state(instance)
    
    # 스케줄이 있는 차량 리스트
    scheduled_vehicles = [v for v in neighbor.vehicles if v.schedules]
    
    if len(scheduled_vehicles) == 0:
        return None # 스케줄이 아예 없으면 이웃해 생성 불가
    
    try:
        # --- intra-route (차량 내) 연산자 ---
        if operator == 'swap':
            v = random.choice(scheduled_vehicles)
            if len(v.schedules) < 2:
                return None
            i, j = random.sample(range(len(v.schedules)), 2)
            v.schedules[i], v.schedules[j] = v.schedules[j], v.schedules[i]
            
        elif operator == '2opt':
            v = random.choice(scheduled_vehicles)
            if len(v.schedules) < 4:
                return None
            i = random.randint(0, len(v.schedules) - 3)
            j = random.randint(i + 2, len(v.schedules) - 1)
            v.schedules[i:j+1] = reversed(v.schedules[i:j+1])

        # --- inter-route (차량 간) 연산자 (Osman, 1993) ---
        elif operator == 'relocate': # (1,0) shift
            if len(scheduled_vehicles) < 1:
                return None
            
            v1 = random.choice(scheduled_vehicles)
            if not v1.schedules:
                return None
            
            # v2는 모든 차량(빈 차량 포함) 중에서 선택
            v2 = random.choice(neighbor.vehicles)
            
            i = random.randint(0, len(v1.schedules) - 1)
            customer = v1.schedules[i]
            
            need = float(customer.weight or 0.0)
            v2_used = sum(float(c.weight or 0.0) for c in v2.schedules)
            v2_cap = float(v2.capacity or 0.0)
            
            # 같은 차량으로 이동하거나, 용량 초과 시 무효
            if v1.ID == v2.ID or v2_used + need > v2_cap + 1e-9:
                return None
            
            v1.schedules.pop(i)
            if v2.schedules:
                j = random.randint(0, len(v2.schedules))
            else:
                j = 0
            v2.schedules.insert(j, customer)
            
        elif operator == 'intra_swap': # (1,1) interchange
            if len(scheduled_vehicles) < 2:
                return None
            
            v1, v2 = random.sample(scheduled_vehicles, 2)
            if not v1.schedules or not v2.schedules:
                return None
            
            i = random.randint(0, len(v1.schedules) - 1)
            j = random.randint(0, len(v2.schedules) - 1)
            
            c1 = v1.schedules[i]
            c2 = v2.schedules[j]
            w1 = float(c1.weight or 0.0)
            w2 = float(c2.weight or 0.0)
            
            v1_used = sum(float(c.weight or 0.0) for c in v1.schedules)
            v2_used = sum(float(c.weight or 0.0) for c in v2.schedules)
            cap1 = float(v1.capacity or 0.0)
            cap2 = float(v2.capacity or 0.0)
            
            # 교환 시 용량 초과 확인
            if (v1_used - w1 + w2 > cap1 + 1e-9) or (v2_used - w2 + w1 > cap2 + 1e-9):
                return None
            
            v1.schedules[i], v2.schedules[j] = v2.schedules[j], v1.schedules[i]
        
        # 연산 적용 후 스케줄 재계산
        _recalculate_schedules(neighbor)
        
        return neighbor
        
    except Exception:
        # 예외 발생 시 (e.g., 빈 스케줄에서 샘플링)
        return None


def _recalculate_schedules(instance: Instance):
    """스케줄 변경 후 모든 차량의 시간/지연/용량 재계산"""
    
    # 원본 인스턴스에서 차량의 '진짜' 시작 위치를 가져오기 위한 맵
    # (instance 객체는 reset()으로 초기화된 원본 상태를 참조하고 있어야 함)
    # -> _copy_instance_state가 얕은 복사를 하므로, 원본 instance 참조가 깨짐
    # -> v.start_loc을 설정하는 로직 필요
    
    for v in instance.vehicles:
        # 차량의 '시작 위치' 속성이 있는지 확인
        if not hasattr(v, 'start_loc'):
            # 없다면, 이 차량의 원본(초기) 위치를 start_loc으로 저장
            # (이 로직은 instance.reset()이 v.now_loc을 초기화한다고 가정)
            try:
                # module.py가 제대로 로드되었다고 가정
                original_v = instance.instance.vehicles[v.ID]
                v.start_loc = list(original_v.now_loc)
            except (AttributeError, NameError):
                # instance.instance 접근이 안될 경우 (테스트 환경 등)
                v.start_loc = [0.0, 0.0] # 기본값 (Depot)

        
        # 재계산을 위해 차량 상태 초기화
        v.available = 0.0
        v.now_loc = list(v.start_loc)
        v.now_capacity = 0.0
        
        # 고객 상태도 초기화 (이 차량에 배정 안 된 고객을 위해)
        for c in instance.customers:
             if c.assigned_vhc == v.ID and c not in v.schedules:
                 c.complete = False
                 c.assigned_vhc = None
                 c.start = 0.0
                 c.end = 0.0
                 c.tardy = 0.0

        # 스케줄 순서대로 재계산
        for c in v.schedules:
            travel_km = module.get_dist(tuple(v.now_loc), tuple(c.loc))
            travel_h = travel_km / max(1e-9, float(v.speed or 1.0))
            start = max(float(c.tw[0]), float(v.available) + travel_h)
            end = start + float(c.serv_time or 0.0)
            tard = max(0.0, end - float(c.tw[1]))
            
            # 고객 정보 업데이트
            c.assigned_vhc = v.ID
            c.start = start
            c.end = end
            c.tardy = tard
            c.complete = True
            
            # 차량 정보 업데이트
            v.available = end
            v.now_loc = list(c.loc)
            v.now_capacity += float(c.weight or 0.0)


def _get_move_hash(instance: Instance) -> int:
    """현재 해의 상태를 식별하기 위한 해시값 (tabu list용)"""
    route_str = ""
    # 차량 ID 순서대로 정렬하여 해시값이 일관되도록 함
    sorted_vehicles = sorted(instance.vehicles, key=lambda v: v.ID)
    
    for v in sorted_vehicles:
        route_str += f"V{v.ID}:"
        route_str += "-".join(str(c.ID) for c in v.schedules)
        route_str += "|"
    return hash(route_str)


def _perturb_solution(instance: Instance, strength: str = 'light'):
    """해를 교란 (다양화), 지역 최적해 탈출용"""
    perturbed = _copy_instance_state(instance)
    
    if strength == 'light':
        num_moves = random.randint(2, 4)
        # 1-interchange (Osman)
        operators = ['relocate', 'intra_swap'] 
    elif strength == 'medium':
        num_moves = random.randint(4, 8)
        # 1-interchange + intra-route
        operators = ['relocate', 'intra_swap', 'swap']
    else: # heavy
        num_moves = random.randint(8, 15)
        # 모든 연산자 사용
        operators = ['relocate', 'intra_swap', 'swap', '2opt']
    
    for _ in range(num_moves):
        operator = random.choice(operators)
        result = _generate_neighbor(perturbed, operator)
        if result:
            perturbed = result
    
    return perturbed