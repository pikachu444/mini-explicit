# M12 준비 · Radioss 입력 진단

`load_rad`는 첫 오류에서 멈춘다. 메시지의 `파일명:행`은 원본 키워드 위치다.
`data line`은 주석과 빈 줄을 포함해 1부터 센 실제 입력 행이다. 강제운동,
절점 이력, Engine 제어값, 구속·하중 및 주요 단면 옵션에는 두 위치를 함께 표시한다.
다른 기존 카드에서는 헤더 위치와 위반 조건만 표시할 수 있다.
모델 전체의 기하·물리 검증 오류까지 특정 데이터 행에 귀속하지는 않는다.

- `/DEF_SOLID`, `/DEF_SHELL`, `/ANALY`는 해석 기본값을 바꿀 수 있어 거부한다.
- 미지원 `/TH`, `/ANIM`, `/H3D` 계열은 출력 요청 실패로 구분한다.
  기존 `/PRINT[/정수]`는 계속 허용하며 원본 콘솔 인쇄 주기를 적용하지 않는다고 경고한다.
- `/DT`에서 0이 아닌 `Tmin`을 지정하면 해당 값과 최소 시간 간격·질량 스케일링 미지원 사유를 표시한다.
  참조를 뒤에서 해석하는 `/BCS`, `/ADMAS/0`, `/INIVEL`, `/RWALL/PLANE`,
  `/CLOAD`의 잘못된 그룹 ID는 참조한 카드로 추적한다.

## 실제 입력 표본

OpenCourant `b86362f3`의 `qa-tests/miniqa`에서 원본 `*_0000.rad` 81개를
수정 없이 각각 읽었다. 81개 모두 Starter에서 거부되어 완성된 모델은 0개다.
이 표본의 Engine 입력, 시간 적분과 물리 판정은 미실시다. M12a 인장 덱은
[별도 검증](m12.md)에 포함한다.

| 최초 거부 조건 | 덱 수 |
|---|---:|
| `/RANDOM` | 25 |
| `/ANALY` · `/DEF_SHELL` | 23 · 1 |
| `/MEMORY` · `/SPMD` | 8 · 6 |
| `/BEGIN` 데이터 행 수 · `/BEGIN/` · `/BEGIN/0` | 4 · 2 · 1 |
| `/ALE/GRID/DONEA` · `/ALE/GRID/ZERO` · `/ALE/SOLVER` | 2 · 1 · 1 |
| `/MAT/PLAS_JOHNS` 추가 행 | 3 |
| `/MOVE_FUNCT` · `/MAT/LAW66` · Starter 안의 `/RUN` · `/IOFLAG` | 각 1 |

예를 들어 `INTERF/INT_7/fpenmax/data/model_0000.rad`는 53행의 `/DEF_SHELL`에서
멈췄다. `INTERF/INT_25/hexa8/data/model_00_0000.rad`에서는 27행의
`/MAT/PLAS_JOHNS/1` 아래 38행이 지원 범위를 벗어난 추가 행이다.
각 덱에서 최초 거부 뒤의 미지원 항목은 이 집계에 들어가지 않는다.

저장소 루트에서 아래 Python 코드를 가상환경으로 실행하면 덱별 위치와 사유를 다시 볼 수 있다.

```python
from pathlib import Path
from miniexp.io.rad import load_rad

root = Path("../OpenCourant/qa-tests/miniqa")
for path in sorted(root.rglob("*_0000.rad")):
    try:
        load_rad(path)
    except (ValueError, KeyError) as error:
        print(path.relative_to(root), error)
    else:
        print(path.relative_to(root), "model created")
```
