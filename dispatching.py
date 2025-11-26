from __future__ import annotations
from typing import List, Tuple, Optional
import math
import time

try:
    import module
    from module import Customer, Vehicle, Instance, Solution
except ImportError:
    # 모듈이 없을 경우를 대비한 더미 클래스 (실제 실행 시에는 module.py가 있어야 함)
    class Customer: pass
    class Vehicle: pass
    class Instance: pass
    class Solution:
        def __init__(self, alg, inst, obj):
            self.algorithm = alg
            self.instance = inst
            self.objective = obj
            self.status = "INIT"
            self.total_distance = 0.0
            self.unserved_ids = []
            
    class TmpModule:
        def get_dist(self, loc1, loc2):
            return math.sqrt((loc1[0] - loc2[0])**2 + (loc1[1] - loc2[1])**2)
    module = TmpModule()

def dispatch_earliest_vehicle_best_customer(
    instance: Instance,
    *,
    scoring: str = "spt",  # 기본값 SPT
    tie_breaker: str = "nearest",
    use_metaheuristic: bool = False, # 사용 안함
    max_iterations: int = 0,
    max_no_improve: int = 0,
):
    """
    SPT (Shortest Processing Time) Dispatching Rule
    """
    instance.reset()
    
    # Greedy 방식(Constructive Heuristic)으로 해 생성
    sol = _construct_greedy_solution(instance, scoring, tie_breaker)
    
    return sol

def _construct_greedy_solution(instance: Instance, scoring: str, tie_breaker: str):
    """
    Greedy Heuristic
    scoring="spt"일 경우 서비스 시간이 짧은 순서대로 배정합니다.
    """
    customers: List[Customer] = instance.customers
    vehicles: List[Vehicle] = instance.vehicles
    
    cust_by_id = {c.ID: c for c in customers}
    unserved = set(cust_by_id.keys())
    
    total_tardiness = 0.0
    total_distance = 0.0
    
    # 차량 초기화
    for v in vehicles:
        if not hasattr(v, 'start_loc'):
            v.start_loc = [0.0, 0.0]
        v.schedules = []
        v.available = 0.0
        v.now_loc = list(v.start_loc)
        v.now_capacity = 0.0
    
    # 적재 가능 여부 체크 함수
    def feasible_for_vehicle(v: Vehicle, c: Customer) -> bool:
        cap = float(v.capacity or 0.0)
        used = float(v.now_capacity or 0.0)
        need = float(c.weight or 0.0)
        return (used + need) <= cap + 1e-9
    
    # 현재 차량에게 가장 적합한 고객 찾기
    def best_customer_for_vehicle(v: Vehicle):
        best_cid = None
        best_key = None
        best_metrics = None
        
        # 적재 가능한 고객만 필터링
        feasible_ids = [cid for cid in unserved if feasible_for_vehicle(v, cust_by_id[cid])]
        if not feasible_ids:
            return None, None
        
        for cid in feasible_ids:
            c = cust_by_id[cid]
            
            # 거리 및 시간 계산
            travel_km = module.get_dist(tuple(v.now_loc), tuple(c.loc))
            travel_h = travel_km / max(1e-9, float(v.speed or 1.0))
            start = max(float(c.tw[0]), float(v.available or 0.0) + travel_h)
            end = start + float(c.serv_time or 0.0)
            tard = max(0.0, end - float(c.tw[1]))
            
            # === [핵심] Scoring 로직 ===
            if scoring == "spt":
                # 1순위: 서비스 시간 (작은 순)
                primary = float(c.serv_time or 0.0)
                # 2순위: 거리 (SPT가 같다면 가까운 곳)
                secondary = travel_km 
            elif scoring == "delta_tardiness":
                primary = tard
                secondary = end
            elif scoring == "earliest_finish":
                primary = end
                secondary = tard
            else:
                # 기본값: SPT
                primary = float(c.serv_time or 0.0)
                secondary = travel_km

            # Tie-breaker (동점 처리)
            tie1 = travel_km
            tie2 = float(c.tw[1])
            
            # Python 튜플 비교 (앞에서부터 비교)
            key = (primary, secondary, tie1, tie2, cid)
            
            if (best_key is None) or (key < best_key):
                best_key = key
                best_cid = cid
                best_metrics = (travel_km, travel_h, start, end, tard)
        
        return best_cid, best_metrics
    
    # 메인 루프: 모든 고객이 배정되거나 불가능할 때까지 반복
    while unserved:
        # 가용한 시간이 가장 빠른 차량부터 배정 시도
        order = sorted(range(len(vehicles)), 
                       key=lambda k: (float(vehicles[k].available or 0.0), vehicles[k].ID))
        
        chosen_vehicle = None
        chosen_cid = None
        chosen_metrics = None
        
        # 모든 차량에 대해 가장 좋은 고객을 찾아보고, 전체적으로 가장 좋은(가장 시간이 빠른) 옵션 선택
        # (단순 Dispatching에서는 보통 가장 먼저 가용한 차량에게 즉시 배정합니다)
        for k in order:
            v = vehicles[k]
            cid, m = best_customer_for_vehicle(v)
            if cid is not None:
                chosen_vehicle = v
                chosen_cid = cid
                chosen_metrics = m
                break
        
        if chosen_cid is None:
            # 배정 가능한 고객이 없음 (남은 고객은 용량 초과 등으로 배정 불가)
            break
        
        # 배정 확정
        v = chosen_vehicle
        c = cust_by_id[chosen_cid]
        travel_km, travel_h, start, end, tard = chosen_metrics
        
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
        unserved.remove(chosen_cid)
    
    # Solution 객체 생성 및 반환
    try:
        sol = Solution("SPT", instance, obj=total_tardiness)
    except (TypeError, NameError):
        # 모듈이 없을 때를 위한 fallback
        class _Sol:
            def __init__(self, alg, inst, obj):
                self.algorithm = alg
                self.instance = inst
                self.objective = obj
                self.status = "DONE"
        sol = _Sol("SPT", instance, total_tardiness)
    
    sol.total_distance = total_distance
    sol.unserved_ids = sorted(list(unserved))
    sol.status = "INFEASIBLE_CAPACITY" if unserved else "DONE"
    
    return sol