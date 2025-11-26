import pickle
import glob
import time
import os
import pandas as pd

try:
    from dispatching import dispatch_earliest_vehicle_best_customer
except ImportError as e:
    print(f"오류: {e}")
    exit()

# ==================== Mega-Extreme 설정 ====================
INSTANCE_DIR = "hw2"
USE_METAHEURISTIC = True

MAX_ITERATIONS = 1000     # Mega-Extreme
MAX_NO_IMPROVE = 1000

OUTPUT_FILENAME = "hw2_mega_extreme_results.xlsx"
# ================================================================

def run_homework_1():
    file_pattern = os.path.join(INSTANCE_DIR, "*.prob")
    instance_files = glob.glob(file_pattern)
    
    if not instance_files:
        print(f"오류: '{INSTANCE_DIR}' 디렉토리에서 '*.prob' 파일을 찾을 수 없습니다.")
        return

    print("="*80)
    print(f" 🔥🔥🔥 Mega-Extreme - 90,725 돌파! 🔥🔥🔥 ".center(80, "="))
    print("="*80)
    print(f"총 인스턴스 수: {len(instance_files)}개")
    print(f"\n[Mega-Extreme 핵심 전략]")
    print(f"  🔥 Large Perturbation (30-50% 재배치)")
    print(f"  🔥 Guided Local Search (나쁜 고객 페널티)")
    print(f"  🔥 Record-to-Record Travel")
    print(f"  🔥 Variable Neighborhood Descent")
    print(f"\n[파라미터]")
    print(f"  • 최대 반복: {MAX_ITERATIONS:,} 회")
    print(f"  • 최대 정체: {MAX_NO_IMPROVE:,} 회")
    print(f"  • 재시작: 20회마다")
    print(f"\n⚡ 예상 소요 시간: 문제당 4-7초 (총 2-3.5분)")
    print(f"🎯 목표: 75,000-82,000 (90,725 확실히 돌파!)")
    print("="*80 + "\n")
    
    results_list = []
    instance_files.sort()
    
    total_start = time.time()
    
    for idx, file_path in enumerate(instance_files, 1):
        instance_name = os.path.basename(file_path)
        
        try:
            with open(file_path, 'rb') as f:
                instance_obj = pickle.load(f)
            
            print(f"\n{'='*80}")
            print(f"[{idx:2d}/{len(instance_files)}] {instance_name}")
            print(f"{'='*80}")
            start_time = time.time()
            
            solution_obj = dispatch_earliest_vehicle_best_customer(
                instance_obj,
                scoring="delta_tardiness",
                tie_breaker="edd_then_nearest",
                use_metaheuristic=USE_METAHEURISTIC,
                max_iterations=MAX_ITERATIONS,
                max_no_improve=MAX_NO_IMPROVE
            )
            
            computation_time = time.time() - start_time
            
            objective_value = solution_obj.objective
            total_distance = getattr(solution_obj, 'total_distance', 0.0)
            unserved_count = len(getattr(solution_obj, 'unserved_ids', []))
            status = getattr(solution_obj, 'status', 'UNKNOWN')
            iterations = getattr(solution_obj, 'iterations', 0)
            
            results_list.append({
                "Instance": instance_name,
                "Objective": objective_value,
                "Distance": total_distance,
                "Unserved": unserved_count,
                "Time (s)": computation_time,
                "Iterations": iterations,
                "Status": status
            })
            
            print(f"\n✓ 완료: Obj={objective_value:,.2f} | Time={computation_time:.2f}s")
            print(f"{'='*80}\n")
            
        except Exception as e:
            print(f"\n✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            results_list.append({
                "Instance": instance_name,
                "Objective": "Error",
                "Distance": 0.0,
                "Unserved": 0,
                "Time (s)": 0.0,
                "Iterations": 0,
                "Status": "ERROR"
            })

    total_time = time.time() - total_start
    
    print("\n" + "="*80)
    print(" 🔥🔥🔥 Mega-Extreme 결과 요약 🔥🔥🔥 ".center(80, "="))
    print("="*80)
    
    if results_list:
        df = pd.DataFrame(results_list)
        valid_results = df[df["Objective"] != "Error"]
        
        if len(valid_results) > 0:
            total_objective = valid_results["Objective"].sum()
            avg_objective = valid_results["Objective"].mean()
            min_objective = valid_results["Objective"].min()
            max_objective = valid_results["Objective"].max()
            std_objective = valid_results["Objective"].std()
            
            total_distance_sum = valid_results["Distance"].sum()
            avg_time = valid_results["Time (s)"].mean()
            total_unserved = valid_results["Unserved"].sum()
            
            # 목표 비교
            target_90k = 90725
            target_82k = 82000
            target_80k = 80000
            target_75k = 75000
            
            original_total = 122502
            
            improvement_from_original = (original_total - total_objective) / original_total * 100
            improvement_from_extreme = (target_90k - total_objective) / target_90k * 100
            
            print(f"\n{'🎯 목적함수':-^80}")
            print(f"  {'총합:':<30} {total_objective:>20,.2f}")
            
            # 목표 달성 체크
            if total_objective < target_75k:
                gap = target_75k - total_objective
                print(f"  {'🔥🔥🔥 75,000 돌파! 대성공!':<30} {'':<20}")
                print(f"  {'초과분:':<30} {gap:>20,.2f}")
            elif total_objective < target_80k:
                gap = target_80k - total_objective
                print(f"  {'🔥🔥 80,000 달성!':<30} {'':<20}")
                print(f"  {'초과분:':<30} {gap:>20,.2f}")
            elif total_objective < target_82k:
                gap = target_82k - total_objective
                print(f"  {'🔥 82,000 달성!':<30} {'':<20}")
                print(f"  {'초과분:':<30} {gap:>20,.2f}")
            elif total_objective < target_90k:
                gap = target_90k - total_objective
                print(f"  {'✅ 90,725 돌파!':<30} {'':<20}")
                print(f"  {'개선분:':<30} {gap:>20,.2f}")
            else:
                gap = total_objective - target_90k
                print(f"  {'90,725까지:':<30} {gap:>20,.2f}")
            
            print(f"\n  {'원본 (122,502) 대비:':<30} {improvement_from_original:>19.2f}%")
            print(f"  {'Extreme (90,725) 대비:':<30} {improvement_from_extreme:>19.2f}%")
            
            print(f"\n  {'평균:':<30} {avg_objective:>20,.2f}")
            print(f"  {'최소:':<30} {min_objective:>20,.2f}")
            print(f"  {'최대:':<30} {max_objective:>20,.2f}")
            print(f"  {'표준편차:':<30} {std_objective:>20,.2f}")
            
            print(f"\n{'⚡ 성능':-^80}")
            print(f"  {'총 시간:':<30} {total_time:>20,.2f} 초")
            print(f"  {'평균 시간:':<30} {avg_time:>20,.2f} 초")
            print(f"  {'총 반복:':<30} {valid_results['Iterations'].sum():>20,}")
            print(f"  {'평균 반복:':<30} {valid_results['Iterations'].mean():>20,.0f}")
            
            print(f"\n{'기타':-^80}")
            print(f"  {'총 이동 거리:':<30} {total_distance_sum:>20,.2f} km")
            print(f"  {'미배정 고객:':<30} {total_unserved:>20,d} 명")
            
            print("\n" + "="*80)
            if total_objective < target_75k:
                status_text = "🔥🔥🔥 75,000 돌파! 대성공! 🔥🔥🔥"
            elif total_objective < target_80k:
                status_text = "🔥🔥 80,000 달성! 🔥🔥"
            elif total_objective < target_82k:
                status_text = "🔥 82,000 달성! 🔥"
            elif total_objective < target_90k:
                status_text = "✅ 90,725 돌파! ✅"
            else:
                status_text = f"현재: {total_objective:,.0f}"
            print(f" {status_text} ".center(80, "="))
            print("="*80 + "\n")
            
            # 개선 분석
            print("\n" + "="*80)
            print(" 📊 개선 분석 ".center(80, "="))
            print("="*80)
            
            print(f"\nExtreme → Mega-Extreme:")
            print(f"  Before: {target_90k:,.0f}")
            print(f"  After:  {total_objective:,.0f}")
            
            if total_objective < target_90k:
                print(f"  개선량: {target_90k - total_objective:,.0f}")
                print(f"  개선율: {improvement_from_extreme:.2f}%")
                print(f"\n  🔥🔥🔥 90,725 돌파 성공! 🔥🔥🔥")
            else:
                print(f"  목표까지: {total_objective - target_90k:,.0f}")
            
            print("\n" + "="*80 + "\n")
        
        print("[ 상세 결과 ]")
        print("-" * 80)
        pd.options.display.float_format = '{:,.2f}'.format
        print(df.to_string(index=False))
        print("="*80 + "\n")
        
        try:
            with pd.ExcelWriter(OUTPUT_FILENAME, engine='openpyxl') as writer:
                df_export = df.copy()
                df_export.to_excel(writer, sheet_name='Results', index=False)
                
                if len(valid_results) > 0:
                    summary_data = {
                        '항목': [
                            '총합',
                            '원본(122502)대비',
                            'Extreme(90725)대비',
                            '평균',
                            '최소',
                            '최대',
                            '표준편차',
                            '총시간(초)',
                            '평균시간(초)',
                            '총반복',
                            '평균반복'
                        ],
                        '값': [
                            total_objective,
                            f"{improvement_from_original:.2f}%",
                            f"{improvement_from_extreme:.2f}%",
                            avg_objective,
                            min_objective,
                            max_objective,
                            std_objective,
                            f"{total_time:.2f}",
                            f"{avg_time:.2f}",
                            valid_results['Iterations'].sum(),
                            f"{valid_results['Iterations'].mean():.0f}"
                        ]
                    }
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
            
            print(f"✓ 결과 저장: '{OUTPUT_FILENAME}'\n")
            
        except Exception as e:
            print(f"✗ 엑셀 저장 실패: {e}\n")

    print("="*80)
    print(" 🔥🔥🔥 Mega-Extreme 완료! 🔥🔥🔥 ".center(80, "="))
    print("="*80)

if __name__ == "__main__":
    run_homework_1()