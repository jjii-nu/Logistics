import pickle
import glob
import time
import os
import pandas as pd

# --- 필요한 모듈 임포트 ---
try:
    # 1. dispatching.py에서 문제 풀이 함수만 가져옵니다.
    from dispatching import dispatch_earliest_vehicle_best_customer
    
    # (visualize.py는 메트릭 계산에 필요 없으므로 import 삭제)
    
except ImportError as e:
    print(f"오류: {e}")
    print("스크립트 실행에 필요한 모듈(dispatching.py)을 찾을 수 없습니다.")
    exit()

# --- 사용자 설정 ---
INSTANCE_DIR = "hw1" 
# ---------------------

def run_homework_1():
    """
    과제 1: 'hw1' 폴더의 모든 .prob 인스턴스를 처리하고 결과를 요약합니다.
    """
    
    file_pattern = os.path.join(INSTANCE_DIR, "*.prob")
    instance_files = glob.glob(file_pattern)
    
    if not instance_files:
        print(f"오류: '{INSTANCE_DIR}' 디렉토리에서 '*.prob' 파일을 찾을 수 없습니다.")
        return

    print(f"총 {len(instance_files)}개의 인스턴스를 찾았습니다. 처리를 시작합니다...")
    
    results_list = []
    instance_files.sort() 
    
    for file_path in instance_files:
        instance_name = os.path.basename(file_path)
        
        try:
            # 3-1. 인스턴스 객체로 복원
            with open(file_path, 'rb') as f:
                instance_obj = pickle.load(f)
            
            # 3-2. 문제 풀이 및 시간 측정
            print(f"[{instance_name}] 처리 중...")
            start_time = time.time()
            
            # (A) dispatching 함수를 호출하여 'solution_obj'를 받습니다.
            solution_obj = dispatch_earliest_vehicle_best_customer(
                instance_obj,
                scoring="shortest_distance",  # 과제에서 이 설정 사용
                tie_breaker="edd_then_nearest", # 과제에서 이 설정 사용
            )
            
            computation_time = time.time() - start_time
            
            # (B) !!! 수정된 부분 !!!
            # solution_obj에 이미 목적함수 값이 들어 있습니다.
            # dispatching.py 코드(line 210)에 따르면
            # 목적함수(objective)는 'Total Tardiness' (총 지연)입니다.
            objective_value = solution_obj.objective

            # (참고) 만약 '총 이동 거리'를 보고 싶다면:
            # objective_value = solution_obj.total_distance 

            # 3-3. 결과 기록
            results_list.append({
                "Instance": instance_name,
                "Objective Value": objective_value,
                "Computation Time (s)": computation_time
            })
            print(f"[{instance_name}] 완료. (Objective: {objective_value:.4f}, Time: {computation_time:.4f}s)")

        except Exception as e:
            print(f"!!! 오류: {instance_name} 처리 중 예외 발생: {e}")
            results_list.append({
                "Instance": instance_name,
                "Objective Value": "Error",
                "Computation Time (s)": 0.0
            })

    # 4. 최종 결과 요약 리포트 출력
    print("\n" + "="*70)
    print(" [과제 1 최종 요약 보고서] ".center(70, "="))
    print("="*70)
    
    if results_list:
        df = pd.DataFrame(results_list)
        df.set_index("Instance", inplace=True)
        pd.options.display.float_format = '{:,.4f}'.format
        print(df)
        
        # 엑셀 저장
        try:
            summary_filename = "hw1_summary_report2.xlsx"
            df.to_excel(summary_filename)
            print("\n" + "="*70)
            print(f"요약 보고서가 '{summary_filename}' 파일로 저장되었습니다.")
        except Exception as e:
            print(f"\n요약 보고서 엑셀 저장 실패: {e}")
            print("엑셀 저장을 원하시면 터미널에 'pip install openpyxl'을 실행하세요.")
            
    else:
        print("처리된 결과가 없습니다.")

    print("="*70)
    print("모든 인스턴스 처리가 완료되었습니다.")

if __name__ == "__main__":
    run_homework_1()