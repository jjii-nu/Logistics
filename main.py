import pickle
import glob
import time
import os
import pandas as pd

# --- 필요한 모듈 임포트 ---
try:
    from dispatching import dispatch_earliest_vehicle_best_customer
except ImportError as e:
    print(f"오류: {e}")
    print("스크립트 실행에 필요한 모듈(dispatching.py)을 찾을 수 없습니다.")
    exit()

# ==================== 사용자 설정 (균형잡힌 설정) ====================
INSTANCE_DIR = "hw1"
USE_METAHEURISTIC = True

# 균형잡힌 종료 조건
MAX_ITERATIONS = 5000      # 최대 반복 횟수
MAX_NO_IMPROVE = 500       # 개선 없이 지속 가능한 최대 반복

OUTPUT_FILENAME = "hw1_metaheuristic_results.xlsx"
# ===================================================================

def run_homework_1():
    """
    hw1 폴더의 모든 .prob 인스턴스를 메타휴리스틱으로 처리
    균형잡힌 설정: max_iterations=5000, max_no_improve=500
    """
    
    file_pattern = os.path.join(INSTANCE_DIR, "*.prob")
    instance_files = glob.glob(file_pattern)
    
    if not instance_files:
        print(f"오류: '{INSTANCE_DIR}' 디렉토리에서 '*.prob' 파일을 찾을 수 없습니다.")
        return

    print("="*80)
    print(f" 메타휴리스틱 최적화 (균형잡힌 설정) ".center(80, "="))
    print("="*80)
    print(f"총 인스턴스 수: {len(instance_files)}개")
    print(f"메타휴리스틱: {'ON' if USE_METAHEURISTIC else 'OFF'}")
    print(f"\n[종료 조건]")
    print(f"  • 최대 반복 횟수: {MAX_ITERATIONS:,} 회")
    print(f"  • 최대 정체 반복: {MAX_NO_IMPROVE:,} 회")
    print(f"  • 온도 소진: T < 0.01")
    print("="*80 + "\n")
    
    results_list = []
    instance_files.sort()
    
    total_start = time.time()
    
    for idx, file_path in enumerate(instance_files, 1):
        instance_name = os.path.basename(file_path)
        
        try:
            # 인스턴스 로드
            with open(file_path, 'rb') as f:
                instance_obj = pickle.load(f)
            
            print(f"[{idx:2d}/{len(instance_files)}] {instance_name:25s} ", end="", flush=True)
            start_time = time.time()
            
            # 메타휴리스틱 실행
            solution_obj = dispatch_earliest_vehicle_best_customer(
                instance_obj,
                scoring="shortest_distance",
                tie_breaker="edd_then_nearest",
                use_metaheuristic=USE_METAHEURISTIC,
                max_iterations=MAX_ITERATIONS,
                max_no_improve=MAX_NO_IMPROVE
            )
            
            computation_time = time.time() - start_time
            
            # 결과 추출
            objective_value = solution_obj.objective
            total_distance = getattr(solution_obj, 'total_distance', 0.0)
            unserved_count = len(getattr(solution_obj, 'unserved_ids', []))
            status = getattr(solution_obj, 'status', 'UNKNOWN')
            iterations = getattr(solution_obj, 'iterations', 0)
            last_improve = getattr(solution_obj, 'last_improvement', 0)
            
            # 결과 저장
            results_list.append({
                "Instance": instance_name,
                "Objective": objective_value,
                "Distance": total_distance,
                "Unserved": unserved_count,
                "Time (s)": computation_time,
                "Iterations": iterations,
                "Last Improve": last_improve,
                "Status": status
            })
            
            # 진행 상황 출력
            print(f"Obj: {objective_value:8.2f} | {computation_time:6.2f}s | "
                  f"Iter: {iterations:5,d} (last: {last_improve:5,d})")
            
        except Exception as e:
            print(f"ERROR: {e}")
            results_list.append({
                "Instance": instance_name,
                "Objective": "Error",
                "Distance": 0.0,
                "Unserved": 0,
                "Time (s)": 0.0,
                "Iterations": 0,
                "Last Improve": 0,
                "Status": "ERROR"
            })

    total_time = time.time() - total_start
    
    # ==================== 결과 요약 ====================
    print("\n" + "="*80)
    print(" 최적화 결과 요약 ".center(80, "="))
    print("="*80)
    
    if results_list:
        df = pd.DataFrame(results_list)
        valid_results = df[df["Objective"] != "Error"]
        
        if len(valid_results) > 0:
            # 통계 계산
            total_objective = valid_results["Objective"].sum()
            avg_objective = valid_results["Objective"].mean()
            min_objective = valid_results["Objective"].min()
            max_objective = valid_results["Objective"].max()
            std_objective = valid_results["Objective"].std()
            
            total_distance_sum = valid_results["Distance"].sum()
            avg_distance = valid_results["Distance"].mean()
            
            avg_time = valid_results["Time (s)"].mean()
            min_time = valid_results["Time (s)"].min()
            max_time = valid_results["Time (s)"].max()
            
            avg_iter = valid_results["Iterations"].mean()
            min_iter = valid_results["Iterations"].min()
            max_iter = valid_results["Iterations"].max()
            
            total_unserved = valid_results["Unserved"].sum()
            
            # 보기 좋은 출력
            print(f"\n{'목적함수 (Total Tardiness)':-^80}")
            print(f"  {'총합:':<20} {total_objective:>15,.2f}")
            print(f"  {'평균:':<20} {avg_objective:>15,.2f}")
            print(f"  {'표준편차:':<20} {std_objective:>15,.2f}")
            print(f"  {'최소:':<20} {min_objective:>15,.2f}")
            print(f"  {'최대:':<20} {max_objective:>15,.2f}")
            
            print(f"\n{'이동 거리 (km)':-^80}")
            print(f"  {'총합:':<20} {total_distance_sum:>15,.2f}")
            print(f"  {'평균:':<20} {avg_distance:>15,.2f}")
            
            print(f"\n{'계산 시간 (초)':-^80}")
            print(f"  {'전체 실행시간:':<20} {total_time:>15,.2f}")
            print(f"  {'평균:':<20} {avg_time:>15,.2f}")
            print(f"  {'최소:':<20} {min_time:>15,.2f}")
            print(f"  {'최대:':<20} {max_time:>15,.2f}")
            
            print(f"\n{'반복 횟수':-^80}")
            print(f"  {'평균:':<20} {avg_iter:>15,.0f} 회")
            print(f"  {'최소:':<20} {min_iter:>15,.0f} 회")
            print(f"  {'최대:':<20} {max_iter:>15,.0f} 회")
            
            print(f"\n{'기타':-^80}")
            print(f"  {'총 이동거리:':<20} {total_distance_sum:>15,.2f} km")
            print(f"  {'총 미배정:':<20} {total_unserved:>15,d} 명")
            print(f"  {'성공 인스턴스:':<20} {len(valid_results):>15,d} / {len(results_list)}")
            
            print("\n" + "="*80 + "\n")
        
        # 상세 결과 테이블
        print("[ 상세 결과 ]")
        print("-" * 80)
        pd.options.display.float_format = '{:,.2f}'.format
        pd.options.display.max_rows = None
        pd.options.display.width = 120
        print(df.to_string(index=False))
        print("="*80 + "\n")
        
        # 엑셀 저장
        try:
            with pd.ExcelWriter(OUTPUT_FILENAME, engine='openpyxl') as writer:
                # 상세 결과 시트
                df_export = df.copy()
                df_export.to_excel(writer, sheet_name='Detailed Results', index=False)
                
                # 요약 통계 시트
                if len(valid_results) > 0:
                    summary_data = {
                        '항목': [
                            '[ 목적함수 (Total Tardiness) ]',
                            '총합',
                            '평균',
                            '표준편차',
                            '최소',
                            '최대',
                            '',
                            '[ 이동 거리 (km) ]',
                            '총합',
                            '평균',
                            '',
                            '[ 계산 시간 (초) ]',
                            '전체 실행시간',
                            '평균',
                            '최소',
                            '최대',
                            '',
                            '[ 반복 횟수 ]',
                            '평균',
                            '최소',
                            '최대',
                            '',
                            '[ 기타 ]',
                            '총 미배정 고객',
                            '성공 인스턴스'
                        ],
                        '값': [
                            '',
                            total_objective,
                            avg_objective,
                            std_objective,
                            min_objective,
                            max_objective,
                            '',
                            '',
                            total_distance_sum,
                            avg_distance,
                            '',
                            '',
                            total_time,
                            avg_time,
                            min_time,
                            max_time,
                            '',
                            '',
                            avg_iter,
                            min_iter,
                            max_iter,
                            '',
                            '',
                            total_unserved,
                            f"{len(valid_results)} / {len(results_list)}"
                        ]
                    }
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                    
                    # 컬럼 너비 자동 조정
                    for sheet_name in writer.sheets:
                        worksheet = writer.sheets[sheet_name]
                        for column in worksheet.columns:
                            max_length = 0
                            column = [cell for cell in column]
                            for cell in column:
                                try:
                                    if len(str(cell.value)) > max_length:
                                        max_length = len(cell.value)
                                except:
                                    pass
                            adjusted_width = min(max_length + 2, 50)
                            worksheet.column_dimensions[column[0].column_letter].width = adjusted_width
            
            print(f"✓ 결과가 '{OUTPUT_FILENAME}' 파일로 저장되었습니다.")
            print(f"  - 'Detailed Results' 시트: 각 인스턴스별 상세 결과")
            print(f"  - 'Summary' 시트: 통계 요약\n")
            
        except Exception as e:
            print(f"✗ 엑셀 저장 실패: {e}")
            print("  터미널에서 'pip install openpyxl'을 실행하세요.\n")
            
    else:
        print("처리된 결과가 없습니다.")

    print("="*80)
    print(" 모든 인스턴스 처리 완료 ".center(80, "="))
    print("="*80)

if __name__ == "__main__":
    run_homework_1()