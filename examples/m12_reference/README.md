# 압입용 기준 형상

[Starter](indent_0000.rad)와 [Engine](indent_0001.rad)은 향후 강체 펀치 압입에 사용할
곡면과 접촉면을 고정한다. 현재는 [M9의 변형 가능한 압입자](../m9_contact.py)를
자유 평판에 충돌시키는 입력이다. 강체 구속이나 강제 공구 운동은 포함하지 않는다.
OpenCourant `b86362f`의 `qa-tests/miniqa/INTERF/INT_7/small_boule/data/BOULE1V4_0000.rad`는
셸 형상이고 현재 리더가 35행 `/RANDOM`에서 거부하므로 선정하지 않았다.

## 모델과 시간축

- kg, m, s 단위계로 알루미늄 압입자 36개와 평판 48개의 HEX8 요소를 사용한다.
  압입자의 반경은 1 m이고 초기 z 속도는 −35 m/s다. 평판 윗면의 16개 사각형과
  압입자 아랫면의 21개 절점 사이에 마찰 없는 TYPE7 접촉을 지정했다.
  최소 초기 간격 1.1 mm에서 접촉 범위 1 mm까지 여유는 0.1 mm다.
- 종료 시각은 35 µs다. M9 Python 예제의 `dt_max=0.1 µs`와 달리 이 덱은
  `/DT` 계수 0.1로 시간 증분을 정한다. `/TFILE`의 0.1 µs는 출력 간격이다.
  두 모델의 동일 사이클 번호를 같은 물리 시각으로 해석할 수 없다.

## 준비 단계 진단

1. mini-explicit의 `load_rad`로 두 파일을 함께 읽어 모델을 생성했다.
   `indentation("hyperbolic_gap")`과 절점 192개 좌표를 상대오차 1e−12 이내로 확인했고
   요소 연결 순서, 접촉 절점, 면 연결 순서는 모두 일치했다.
2. OpenCourant Windows 20261011, 단일 스레드에서 같은 파일을 순서대로 실행했다.
   Starter는 오류와 경고가 각각 0건이고 Engine은 516사이클에 정상 종료했다.
   `th_to_csv_win64.exe indentT01`로 변환한 첫 표본과 마지막 표본(34.96903 µs)의
   z 운동량은 모두 −1.741824 kg·m/s였다. 마지막 표본의 운동 에너지는 19.98512 J,
   내부 에너지는 9.560523 J였다.
3. mini-explicit CPU 배정도는 기준 커밋 b68eca9와 M12a에서 모두 790사이클에
   35 µs까지 도달했다. 종료 z 운동량은 −1.741824 kg·m/s다. 두 버전에서 에너지 이력을
   34.96903 µs로 선형 보간한 값이 아래 표시 자릿수까지 같았다.

| 34.96903 µs | 운동 에너지 J | 내부 에너지 J | 아워글라스 에너지 J |
|---|---:|---:|---:|
| mini-explicit | 16.574062 | 6.708954 | 6.390758 |
| OpenCourant | 19.985120 | 9.560523 | 0 |

이 덱은 형상과 입력 확인 용도다. Isolid 24에서 mini-explicit은 FB 안정화 일을
별도 집계한다. 에너지 항목을 합쳐도 운동 에너지 차이가 남는다. 정식화와 접촉의
기여를 분리하지 못했으므로 물리 동등성 판정은 보류한다. 강체 펀치 검증에는
이 결과를 합격 근거로 사용할 수 없다.

```powershell
.venv\Scripts\python.exe -m examples.run_solver examples/m12_reference/indent_0000.rad --device cpu --precision float64 --out output/indent
```
