# 범용 미니 explicit FEM 솔버 개발 계획

이 문서 전체가 작업 지시다. `D:\Codes\MiniExplicit` 폴더를 만들고 이 문서를 `PLAN.md`로 저장한 뒤, M0부터 순서대로 진행해.

## 1. 목표

OpenCourant(OpenRadioss 포크)와 같은 절차로 동작하는 작은 범용 explicit FEM 솔버를 만든다. 예제 하나만 푸는 코드가 아니라, 입력 파일로 격자·물성·요소·접촉을 바꿔 가며 쓸 수 있어야 한다. 코드는 간결하고 알아보기 쉽게 유지한다.

## 2. 확정된 스펙 (사용자 결정)

| 항목 | 결정 |
|---|---|
| 언어·GPU | Python + NVIDIA Warp. GPU가 없으면 CPU로 동작해야 하고, CPU에서도 너무 느리면 안 된다 |
| 요소 | 8절점 육면체 → 4절점 사면체 → 4절점 쉘 → 보·트러스·스프링. 하나씩 추가하고 추가할 때마다 테스트 |
| 접촉 | 강체벽, 절점-면 범용 접촉, 자기 접촉, Tied 접촉 |
| 입력 | Radioss `.rad` 일부 호환을 먼저, 그다음 LS-DYNA `.k` 일부 호환 |
| 금속 물성 | 탄성, Johnson-Cook, 표 형식 탄소성, 속도 의존 해석식 모델, 이방성 소성, 파손·요소 삭제 |
| 비금속 물성 | 초탄성 고무, 폼, 복합재·직교이방성, 점탄성 |
| 물성 범위 | OpenCourant의 재료 법칙을 참고하되, 위 목록과 겹치는 것부터 순서대로. 단순 이식이 아니라 이해한 뒤 간결하게 다시 쓴다 |
| 라이선스 | 법무 검토에서 OpenCourant 코드 이식까지 허용됨 |

## 3. 작업 규칙

- 명령 실행은 네가 전부 한다. 사용자에게 시키지 마.
- 스펙이 불명확하면 추측해서 만들지 말고 사용자에게 질문해.
- 마일스톤 하나를 끝낼 때마다 테스트를 돌려 통과 수치를 보고하고, 통과하기 전에는 다음으로 넘어가지 마.
- Warp API는 기억에 의존하지 말고 공식 문서와 설치된 패키지를 확인하고 써.
- 오래 걸리는 단계는 시작 전에 예상 시간을 말해.
- 이식 방식: 원본 루틴을 줄 단위로 옮기지 마. 먼저 읽고 수식과 알고리즘을 이해한 다음, 그 내용을 간결하고 읽기 쉬운 코드로 다시 써. 원본의 레거시 분기, 쓰이지 않는 옵션, 출력용 부가 계산은 가져오지 마.
- 라이선스: 이 솔버는 AGPL v3 파생 저작물이다.
  - 저장소에 AGPL v3 `LICENSE`를 두고, README에 OpenCourant에서 파생됐음을 밝혀.
  - 원본을 참조해 작성한 파일에는 원본 경로와 원 저작권 고지를 주석으로 남겨.
  - 원본 소스는 `D:\Codes\OpenCourant`에 clone해서 참조해 (`--depth 1`, LFS 제외). 폴더는 현재 비어 있다.

## 4. 이미 확인된 사실

- `pip install warp-lang` 으로 Warp 1.19.0이 설치되고, CUDA 드라이버가 없어도 `cpu` 장치로 동작한다 (Linux x86-64에서 확인).
- Warp 1.20부터 Python 3.10 지원이 빠진다. Python 3.11 이상을 써.
- 1.19.0에 있는 것: `vec3d`, `mat33d`, `atomic_add`, `atomic_min`, `inverse`, `determinant`, `transpose`, `trace`, `ddot`, `HashGrid`, `Mesh`, `Bvh`, `struct`, `func`, `where`.
- 1.19.0에서 모듈 속성으로 보이지 않은 것: `identity`, `mesh_query_point_no_sign`. 커널 내장 함수일 수 있으니 문서에서 확인해.
- 확인하지 못한 것: Warp CPU 장치의 멀티스레드 여부, GPU 경로 전체. 이전 환경에 GPU가 없었다.
- NumPy 시제품으로 아래 5.6의 육면체 정식화를 돌렸을 때, 거친 격자(1,296 요소)에서 70 µs까지 에너지 합/초기값이 1.008로 유지됐다. 그 뒤 벽 근처 요소가 뒤집혀(부피 음수) 실패했다. 요소 반전 대책이 M1에 필요하다.

## 5. 설계

### 5.1 폴더 구조

```
miniexp/
  precision.py     실수형 별칭 (float32/float64 전환)
  model.py         Model: 절점, 파트, 요소 블록, 물성, 구속, 초기 조건, 접촉 정의
  solver.py        시간 루프
  materials/       법칙 하나당 파일 하나 + failure.py
  elements/        hex8.py, tet4.py, shell4.py, bar1d.py
  contact/         rwall.py, node_surface.py, tied.py
  io/              rad.py, lsdyna.py, vtk.py
tests/             마일스톤별 pytest
examples/          입력 덱과 실행 스크립트
```

### 5.2 한 사이클 (OpenCourant 대응 루틴)

1. 절점력 0으로 초기화
2. 접촉력 계산 (`INTFOP2`)
3. 요소 블록별 내력 계산: 변형률 속도 → 재료 법칙 → 절점력 (`FORINT`, `FORINTC`)
4. 요소별 안정 시간 간격의 최솟값 (Courant 조건)
5. 가속도 = 힘 / 질량 (`ACCELE`)
6. 운동학적 조건: 구속, 강체벽, Tied (`BCS`, `RGWAL`)
7. leapfrog: `v += 0.5*(dt_old+dt)*a`, `x += dt*v`
8. 출력 시점이면 VTK와 에너지 이력 기록 (`SORTIE_MAIN`)

응력 갱신에는 직전 스텝 크기 `dt_old`를 쓴다. 첫 사이클은 `dt_old = 0`.

### 5.3 설계 원칙

- 상태 배열은 전부 장치(GPU 또는 CPU)에 상주시킨다. 사이클마다 호스트로 내려받는 것은 `dt` 스칼라 하나뿐이어야 한다.
- 요소는 (요소 종류, 재료 법칙)이 같은 것끼리 블록으로 묶는다. OpenCourant의 요소 그룹과 같은 개념이다. 블록마다 커널 하나를 `wp.launch` 하고, Python 수준의 요소 루프는 금지.
- 요소 커널은 절점력을 `wp.atomic_add`로 조립하고, 시간 간격은 `wp.atomic_min`으로 줄인다.
- 정밀도는 환경 변수 하나로 float32/float64를 전환한다. 기본은 float64.
- 요소 인터페이스는 통일한다: `init(model) → 블록 상태`, `mass(...)`, `force_kernel(...)`.

### 5.4 물성 구조

- 법칙 하나가 파일 하나다. 파일마다 파라미터 구조체(`wp.struct`), 응력 갱신 함수(`wp.func`), 상태 변수 개수, 음속 계산을 둔다.
- 파일 머리말에 지배 방정식, 파라미터 표, 대응하는 OpenCourant 법칙 번호와 원본 경로를 적는다.
- 블록이 (요소 종류, 법칙)으로 나뉘므로 커널 안에 법칙 분기를 두지 않는다. 요소 커널을 법칙 함수로 특수화하는 방법(Warp의 클로저 커널 등)은 문서에서 확인하고 정해.
- 적분점 상태 변수는 법칙별 개수의 범용 배열로 둔다.
- 파손은 재료 법칙과 분리한 별도 모듈로 두고, 어떤 법칙에도 붙일 수 있게 한다. 요소 삭제 시 질량, 접촉면, 시간 간격 계산에서 제외되는지 확인해.
- 새 법칙을 추가하는 절차를 `materials/README.md`에 10줄 이내로 적어.

구현 순서와 OpenCourant 대응 후보는 아래와 같다. 법칙 번호는 기억에 따른 후보이니 clone 후 원본에서 확인해.

| 순서 | 물성 | OpenCourant 대응 후보 | 필요한 요소 |
|---|---|---|---|
| 1 | 탄성 | LAW1 | 전부 |
| 2 | Johnson-Cook 탄소성 | LAW2 | 전부 |
| 3 | 표 형식 탄소성 (속도별 곡선) | LAW36 | 전부 |
| 4 | 속도 의존 해석식 (Cowper-Symonds, Zerilli-Armstrong) | LAW44, LAW2의 옵션 | 전부 |
| 5 | 파손·요소 삭제 (소성 변형률 기준, Johnson-Cook 파손) | `/FAIL` 계열 | 전부 |
| 6 | 초탄성 고무 (Ogden, Mooney-Rivlin) | LAW42 | 솔리드 |
| 7 | 폼 (압축 곡선 입력) | LAW70 | 솔리드 |
| 8 | 점탄성 (Prony 급수) | LAW34, `/VISC/PRONY` | 솔리드 |
| 9 | 이방성 소성 (Hill) | LAW32, LAW43 | 쉘 |
| 10 | 복합재·직교이방성 (Tsai-Wu) | LAW25 | 쉘 (층별 적분점) |

### 5.5 원본 위치

| 기능 | OpenCourant 원본 |
|---|---|
| 시간 루프 | `engine/source/engine/resol.F`, 설명은 `doc/ENGINE_TIME_LOOP_documentation.md` |
| 솔리드 요소 | `engine/source/elements/forint.F` → `solid/solide/sforc3.F`(육면체), `solid/solide4/s4forc3.F`(사면체) |
| 쉘 요소 | `engine/source/elements/forintc.F` → `shell/coque/cforc3.F` |
| 보·트러스·스프링 | `elements/beam/pforc3.F`, `elements/truss/tforc3.F`, `elements/spring/rforc3.F` |
| 접촉 | `engine/source/interfaces/interf/intfop2.F` → `int07/i7mainf.F`(절점-면) |
| 조립·적분 | `engine/source/assembly/` (`accele.F` 등), 시간 간격은 `engine/source/time_step/` |
| 재료 | `engine/source/materials/` 아래. 정확한 파일은 확인하지 못했다 |
| GPU 커널 참고 | `engine/source/elements/shell/coque/shell_*_kernel.cu` (CUDA, 4절점 쉘 + LAW2) |

강체벽, Tied 접촉, 입력 리더의 원본 위치는 확인하지 못했다. 각 파일 상단의 `!||--- calls` 헤더를 따라가 찾아.

### 5.6 8절점 육면체 정식화 (시제품 기준, 원본과 다르면 원본을 따름)

- 1점 적분. 중심에서 `J = Σ x_a ⊗ dN_a/dξ`, `B = dN/dξ · J⁻¹`, `V = 8·det J`.
- 속도 구배 `L = Σ v_a ⊗ B_a`, `D = sym L`, `W = skew L`.
- 응력: Jaumann 회전 보정 `σ += dt(Wσ − σW)`, 탄성 예측, von Mises radial return.
- 체적 점성: 압축 중일 때 `q = ρh(1.5·h·trD² − 0.06·c·trD)`, `h = V^(1/3)`.
- 절점력 `f_a = −V(σ − qI)·B_a`.
- hourglass: Flanagan-Belytschko 점성형. `γ = Γ − B·(xᵀΓ)`, 계수 `0.1·ρ·c·V^(2/3)/4`.
- 시간 간격: `dt = 0.9 / (c·sqrt(2·ΣB²))`, `c = sqrt((K+4G/3)/ρ)`.

## 6. 마일스톤

각 마일스톤은 "구현 → pytest → 수치 보고" 순서로 끝낸다.

| 단계 | 내용 | 통과 기준 |
|---|---|---|
| M0 | 뼈대: Model, 시간 루프, 집중 질량, VTK 출력, 에너지 이력, 정밀도 전환 | 힘이 없는 자유 비행에서 운동량·에너지 보존 |
| M1 | 8절점 육면체, 탄성, Johnson-Cook, 강체벽 | 6.1의 세 가지 |
| M2 | `.rad` 리더 최소판: `/NODE`, `/BRICK`, `/PART`, `/MAT/LAW1`, `/MAT/LAW2`, `/PROP/SOLID`, `/INIVEL`, `/BCS`, `/GRNOD`, `/RWALL`, 엔진 파일의 종료 시각과 출력 간격 | M1의 Taylor bar를 `.rad` 덱으로 돌려 같은 결과. 이후 기능을 추가할 때마다 키워드를 늘린다 |
| M3 | 물성 1차: 표 형식 탄소성, 속도 의존 해석식, 파손·요소 삭제 | 6.2 |
| M4 | 4절점 사면체 | 패치 테스트, 탄성파 속도. Taylor bar에서 체적 잠김으로 육면체보다 뻣뻣한지 확인하고 보고 |
| M5 | 물성 2차: 초탄성 고무, 폼, 점탄성 | 6.2 |
| M6 | 4절점 쉘 (Belytschko-Tsay, 두께 방향 적분점, hourglass) | 외팔 판의 처짐과 1차 고유진동수가 이론값과 5% 이내 |
| M7 | 물성 3차: 이방성 소성, 복합재·직교이방성 | 6.2 |
| M8 | 트러스, 보, 스프링 | 스프링-질량 주기, 트러스 탄성파 속도, 외팔보 1차 고유진동수가 이론값과 2% 이내 |
| M9 | 절점-면 penalty 접촉 (공간 탐색은 `wp.HashGrid` 또는 `wp.Bvh`), Coulomb 마찰 | 두 블록 충돌에서 운동량 보존, 경사면 미끄럼이 마찰 이론과 일치, 관통 없음 |
| M10 | 자기 접촉 | 박판 튜브 압괴에서 접힌 면이 서로 관통하지 않음 |
| M11 | Tied 접촉 (운동학적 구속) | 격자가 맞지 않는 두 블록을 붙여 인장했을 때 단일 격자 결과와 2% 이내 |
| M12 | LS-DYNA `.k` 리더 (M2와 같은 범위의 키워드) | 같은 모델의 `.rad`와 `.k`가 같은 결과 |
| M13 | 성능 | 6.3 |

### 6.1 M1 검증

1. **패치 테스트**: 단축 인장에서 모든 요소의 응력이 균일하고 `σ = E·ε`와 일치.
2. **탄성파**: 가는 봉에 충격을 주었을 때 파면 속도가 `sqrt(E/ρ)`와 2% 이내.
3. **Taylor bar** (Abaqus 벤치마크 "Impact of a copper rod"): 길이 32.4 mm, 반경 3.2 mm, 227 m/s, E 110 GPa, ν 0.3, ρ 8970 kg/m³, 완전소성 항복응력 314 MPa, 80 µs. 기준값은 길이 감소 13.10~13.18 mm, 반경 증가 5.52~6.06 mm. 에너지 합/초기값이 0.95~1.02 범위.

### 6.2 물성 검증 (M3, M5, M7)

법칙마다 요소 하나짜리 테스트를 만들고, 해석해와 1% 이내로 일치해야 통과다.

| 물성 | 테스트 |
|---|---|
| 표 형식 탄소성 | 단축 인장 응답이 입력 곡선을 따라감. 두 속도 곡선 사이에서 보간이 맞음 |
| 속도 의존 해석식 | 변형률 속도를 바꿔 항복응력이 식과 일치 |
| 파손·요소 삭제 | 기준 변형률에서 요소가 삭제되고, 삭제 후 힘이 0 |
| 초탄성 고무 | 단축·이축 신장에서 Ogden 닫힌 해와 일치, 큰 변형(신장비 3)까지 안정 |
| 폼 | 단축 압축 응답이 입력 곡선을 따라감, 제하 거동 확인 |
| 점탄성 | 계단 변형 후 응력 이완이 Prony 급수와 일치 |
| 이방성 소성 | 0°, 45°, 90° 방향 항복응력과 r 값이 Hill 식과 일치 |
| 복합재 | 적층판 강성이 고전 적층 이론과 일치, 층별 파손 기준 동작 |

가능하면 같은 테스트를 OpenCourant 실행 파일로도 돌려 응력-변형률 곡선을 겹쳐 비교해.

### 6.3 M13 성능

- CPU와 GPU에서 요소 10만, 100만 개 모델의 사이클당 시간을 측정해 보고한다.
- CPU가 단일 스레드라 느리면 원인과 대안(Warp 설정, 블록 분할)을 조사해 사용자에게 선택지를 제시한다.
- float32와 float64의 속도·결과 차이를 보고한다.
- 가능하면 같은 `.rad` 덱을 OpenCourant 실행 파일로도 돌려 결과와 속도를 비교한다.

## 7. 범위 밖 (요청이 있을 때만)

MPI 분산 병렬, ALE, SPH, 에어백, 내재적 해석, 질량 스케일링, 재시작 파일, 위 목록에 없는 재료 법칙.
