# `mini-explicit` 아키텍처 가이드 (Architecture Manual)

> 본 문서는 새로운 구성 방정식·파손 기준·요소 정식화·입력 키워드를 안전하게 확장하려는 개발자 및 LLM 기여자를 위한 설계 지침입니다. 규범적 계약의 원본은 저장소 루트의 [AGENTS.md](../AGENTS.md)입니다.

## 1. 단방향 계층 구조와 두 가지 성능 불변식

![단방향 계층 아키텍처](figures/architecture_layers.svg)

`miniexp/`는 아래 의존 방향을 **AST 테스트(`tests/test_phase_c_infra.py`)로 강제**합니다.

```text
precision.py
  -> model/              (순수 Python + NumPy IR & EnergyHistory; Warp 임포트 금지)
    -> materials/        (구성 방정식 & 조합 가능 파손 스펙)
      -> elements/       (요소 정식화 & 무상태 블록 핸들러)
        -> contact/      (강체벽, 절점–면 및 모서리–모서리 페널티 접촉)
          -> resources.py (Warp-free 바이트 추정 + 실시간 VRAM/RAM 실행 계획)
            -> solver.py (RESOL 시간적분 & OutputSink 프로토콜; io 임포트 0건)
              -> io/     (VtkWriter, units.py, Radioss/LS-DYNA 리더)
```

### 반드시 유지해야 하는 성능 불변식
1. **디바이스 상주 핫 루프** — 매 주기 호스트는 `dt_min_buf[0]`와 `status_buf`의 시간 증분과 상태 플래그만 읽습니다.
2. **요소 커널 특화** — `Model.build_element_blocks()`가 `(elem_type, law_type, failure_type, formulation)`별로 묶습니다. 호스트는 블록과 정밀도에 맞는 Warp 커널을 `functools.lru_cache`에서 선택합니다. 요소별로 재료·파손 법칙을 분기하지 않습니다.
3. **Warp 모듈 제약**: `@wp.kernel`, `@wp.func`, `@wp.struct`가 있는 파일에는 절대 `from __future__ import annotations`를 쓰지 않습니다.

---

## 2. 모듈 맵 및 메모리 설계

- **`miniexp/model/`** — `core.py`에 `Model`, `properties.py`에 단면과 메모리 산정식, `entities.py`에 `Part`·`ElementMesh`·`ElementBlock`과 경계조건·하중, `history.py`에 에너지 이력을 둡니다. `materials.py`가 `resolve_state_cols()`와 `estimate_material_table_bytes()`를 제공합니다. 이 패키지는 Warp 없이 임포트할 수 있습니다.
- **`miniexp/materials/`**: `base.py`(`MaterialLawSpec` + 선택적 `@wp.func` `yield_stress`/`hardening_modulus`, `make_j2_yield_stress`/`make_j2_hardening`), `return_mapping.py`(단위 불변 J2 허용오차 `tol = nr_tol * s_eq`), 구성 방정식(`law01`, `law02_jc`, `law02_za`, `law34`, `law36`, `law42`, `law44`, `law70`), `failure.py`.
- **`miniexp/_solver_kernels.py` / `miniexp/solver.py`**: 순수 Warp 절점 커널(`@wp.kernel`, 병진 + M6 6-DOF 회전 6개 커널)과 호스트 `RESOL` 루프 오케스트레이션을 물리 분리했습니다. `solver.py`는 `@wp.*` 데코레이터 0개를 유지하며 `has_rotational_dofs`일 때만 `omega`/`alpha`/`moment`/`rot_mass`를 지연 할당하고, `OutputSink` 프로토콜(`write_frame`, `finalize`)로 `solver -> io` 역방향 의존을 완전히 제거했습니다.
- **`miniexp/_contact_orchestrator.py`** — 솔버 계층의 호스트 전용 모듈입니다. `Solver`의 접촉 버퍼를 초기화하고 접촉 시작·종료 시각에 맞춰 시간 증분과 반스텝별 충격량을 조정합니다. 접촉력 조립과 강체벽을 고려한 이동 예측을 순서대로 실행하고, 접촉 오류와 해석 종료 후 비활성화된 절점·모서리 정보를 처리합니다.
- **`miniexp/elements/` (커널/호스트 분리)**:
  - 호스트 전용(`@wp.*` 0개): `__init__.py`(`ElementHandler` 프로토콜 — 6-DOF 선택 인자), `_common.py`(공통 패킹·추정·`init_geom` 런처·응력 추출, `searchsorted` fail-fast), `hex8.py`, `tet4.py`, `shell4.py`(공통 `_ShellHandler` 기반 BT `Ishell=1` / QEPH `Ishell=24` 디스패치), `tri3.py`(`Tri3Handler`, `Ish3n=1/2`), `truss.py`, `beam.py`, `spring.py`.
  - 순수 Warp 커널 전용(`fuse_fp: False`): `_kernel_common.py`(`make_material_dispatch`), `_hex8_kernels.py`, `_tet4_kernels.py`, `_shell_common.py`(Gauss-Legendre 및 TYPE1 `1..9`, `Shell4PropParams`, 정밀도별 평면응력 secant), `_shell_section.py`(원자적 `History` 스냅샷/원복, `N=1` 막 전용 처리, `H/(H+E)` 접선계수·라이브 파이버 집계), `_shell4_kernels.py`(BT 4절점 쉘), `_shell4_qeph_kernels.py`(QEPH `Ishell=24` 무차원 스핀 투영 + 12열 물리적/점성 안정화), `_tri3_kernels.py`(C0 `/SH3N`, 극회전 응력 이송, 연성 안정시간 상한), `_bar1d_common.py`, `_truss_kernels.py`, `_beam_kernels.py`, `_spring_kernels.py`.
  - 호스트 코드 수정 시 CUDA PTX 캐시가 무효화되지 않습니다(AST 테스트로 강제).
- **`miniexp/resources.py`** — `estimate_model_memory()`와 `query_host_memory()`는 Warp 없이 동작합니다. 기본 추정기와 요소 핸들러가 `ElementBlock.estimate_block_bytes()`를 통해 같은 단면별 산정식을 사용합니다.
  - **정밀도 비타협 원칙**: `device="auto"`에서 VRAM이 부족하면 `float64`를 유지한 채 CPU RAM으로 폴백하며(`ResourceWarning`), 명시적 `device="cuda:0"` 지정 시에는 즉시 `MemoryError`를 발생시킵니다.
- **`miniexp/io/rad/`**: `cards.py`, `starter.py`(카드 파서), `properties.py`(`/PROP/SOLID`, `/PROP/SHELL` 분리 파서 — `Ishell=1/24`, `Ish3n=1/2`, QEPH `Dn=0.015`, `Iplas=0` 경고 / `Iplas=2` 거부), `properties_1d.py`(TYPE2/3/4/13), `resolve.py`(전역 참조 해결), `unit_scale.py`(참조 해결 후 단위 환산), `materials.py`(탄성·금속 J2 소성), `materials_nonlinear.py`(M5 `LAW34`/`PRONY`/`LAW70`/`LAW42`/`FAIL/JOHNSON`), `engine.py`.
- **`miniexp/io/units.py`**: 상용 OpenRadioss/LS-DYNA 단위계 환산표(`unit_code.F` 접두사 + `t`/`tonne`/`in`/`ft`). 모호한 토큰(`ton`, `KG`)은 `ValueError`로 명시 거부합니다.

### 2.1 M7 쉘 전용 물성과 적층 데이터 흐름

1. **입력과 단위** — `model/material_base.py`가 `Material`과 `FailureModel`을 정의하고, `model/shell_materials.py`가 Hill·복합재 입력을 검증합니다. `io/rad/materials_shell.py`에서 읽은 LAW43의 함수 ID는 `resolve.py`에서 모든 `/FUNCT`를 읽은 뒤 해소합니다. 이후 강도·일 밀도·속도·층 두께와 위치를 작업 단위로 한 번 환산합니다. `Model`은 Python 입력에도 같은 파손 한계와 요소 호환성 검사를 적용합니다.
2. **단면 패킹** — `io/rad/properties.py`가 TYPE9의 기준 벡터와 각도, TYPE10/11의 아래쪽부터 정렬한 `ShellPly`를 `ShellProperty`에 저장합니다. `model/properties.py`의 `ShellProperty.section_points()`가 물리 좌표와 가중치, 각도의 cos/sin을 만들고 `elements/shell4.py`가 BT와 C0에 공통으로 패킹합니다. 블록의 최대 적분점 수를 기준으로 이력을 할당하며, 요소별 방향 벡터와 LAW25 막 점성 이력은 `resources.py`의 메모리 추정에도 포함됩니다.
3. **재료 호출** — `MaterialLawSpec.is_plane_stress=True`이면 `_shell_section.py`가 재료축에서 직접 평면응력 업데이트를 호출합니다. `law32_hill.py`의 멱법칙과 `law43_hill_tab.py`의 가변 길이 표는 `_hill.py`의 연관 유동 복귀 사상과 상태 3열을 공유합니다. `law25_composite.py`는 소성일·변형률·손상 6열과 별도 `CompositeFailure` 파단 이력 1열을 사용합니다. 3D 재료의 secant 반복은 기존 경로를 따릅니다.
4. **결과 반영** — `integrate()`는 비수렴 시 단면 이력을 복원하고 상태 코드 4를 기록합니다(`ok=0`). 정상 단면은 합력과 모멘트를 조립합니다(`ok=1`). 전 단면 파손 시(`ok=2`) BT·C0·QEPH는 유한한 구성 일만 내부에너지에 한 번 더하고 힘·점성·hourglass 계산을 종료합니다. 삭제 플래그가 활성 질량 재조립을 요청합니다.

### 2.2 M8 단면별 검증과 1차원 요소 블록

`Property`가 요소 호환성(`validate_for_element`), 재료 필요 여부(`requires_material`), 정식화(`formulation_for`), 회전 자유도(`has_rotational_dofs`)와 블록 메모리(`estimate_block_bytes`)를 결정합니다. 예를 들어 `spring`이라는 요소 이름만으로는 회전 관성이 필요한지 알 수 없습니다.

| 단면 | 블록 키의 요소·정식화 | 절점 자유도 | 주요 요소별 저장량 |
|---|---|---|---|
| `TrussProperty` | `truss`, 0 | 병진 3 | 축응력, 현재 단면적, 재료·파손 이력 |
| `BeamProperty` | `beam`, 0 | 병진 3 + 회전 3 | 합력·모멘트 6성분, 국소 y축, 재료·파손 이력 |
| `SpringProperty` | `spring`, 4 | 병진 3 | 신장, 축력 |
| `SpringBeamProperty` | `spring`, 13 | 병진 3 + 회전 3 | 변형 6성분, 합력·모멘트 6성분, 국소 y축 |

1. **입력 검증** — `Model._section_material()`은 재료가 필요한 단면에서 `Material.validate_section()`을 호출합니다. 스프링은 `Part.material_id=None` 또는 0만 받으며 재료·파손 키가 모두 `None`입니다. `io/rad/resolve.py`는 TYPE4의 `fct_ID11` 참조를 단위 변환 전에 해소합니다. 방향 절점은 `orientations` 배열에 벡터로 저장하므로 두 끝점만 연결성 배열에 들어갑니다.
2. **메모리 계획** — 블록은 모든 단면이 같은 형식과 정식화를 사용하는지 확인한 뒤 단면에 크기 계산을 위임합니다. 초기 길이는 두 정밀도에서 모두 `float64`입니다. TYPE4는 곡선을 쓰는 경우에만 점 좌표와 단면별 CSR 오프셋을 더합니다. `tests/test_phase_c_infra.py`에서 추정치와 실제 Warp 배열의 크기를 대조합니다.
3. **조립과 시간 적분** — `Solver`와 자원 계획기는 `ElementBlock.has_rotational_dofs`를 확인합니다. 보·TYPE13·쉘이 하나라도 있으면 회전 배열을 할당합니다. 회전 구속과 0이 아닌 초기 각속도는 이 블록들이 참조하는 절점에만 지정할 수 있습니다. 보와 트러스의 공통 절점도 여기에 포함됩니다. 기하와 질량 커널은 재료·파손 법칙과 독립적으로 캐시합니다. 요소가 삭제되면 활성 블록만 순회해 절점 질량과 회전 관성을 `float64`로 다시 조립합니다.

TYPE4와 TYPE13의 커널은 블록별로 분리합니다. TYPE4 선형 단면과 표 형식 곡선 단면도 `Property.block_group_key()`로 별도 블록으로 나누고, `wp.static(not tabulated)`로 컴파일 타임에 특수화해 커널 내부 런타임 분기를 없앱니다(기하·질량 커널은 공유 캐시). 재료 법칙과 파손 기준은 커널 생성 시 결정합니다.
4. **출력** — 네 단면을 모두 `VTK_LINE`으로 씁니다. 공통 필드는 `active`, `axial_force`입니다. 트러스의 `axial_stress`·`area`, 보의 `shear_y`·`shear_z`·`torque`·`moment_y`·`moment_z`, 두 스프링의 `elongation`, TYPE13의 `moment_mag`를 블록 순서로 병합합니다. 해당 필드가 없는 블록은 0으로 채우므로 혼합 모델의 결과는 `RunResult.cell_blocks`와 함께 읽습니다.

---

#### 쉘 단면의 점성 이력

TYPE1의 Ishell=24는 입력된 Dn과 별도로 요소 그룹의 기본 막 점성 Dm=0.015를 사용합니다. 같은 속성을 공유하는 삼각형에도 적용합니다. 단면 점성이 있는 블록만 이전 막 점성 응력 세 성분을 요소별로 보관합니다. `ElementBlock.shell_property_bytes`와 할당 경로는 같은 조건을 사용합니다. 등방성 블록은 속성당 실수 8개 크기와 점성 이력이 있으면 요소당 실수 3개 크기를 더합니다. 섬유 응력은 점성 합력을 더하기 전 값입니다.

### 2.3 M9 접촉면과 디바이스 상태

1. **입력과 추출** — `io/rad/contact.py`에서 카드 옵션을 `model/contact.py`의 `ContactSurfaceSpec`과 `PenaltyContact`로 변환합니다. 단면이 면 연결 순서·반두께·강성식을 제공하고 재료가 필요한 계수를 반환합니다. `extract_surface()`는 솔리드 면의 정렬된 절점 키를 `np.lexsort`로 묶어 공유 면을 제거하고 요소 중심에서 본 외향 법선을 확인합니다. 쉘은 중립면을 사용하고 선 요소는 제외합니다. 삼각형은 네 번째 인덱스가 −1입니다. `node_to_segments()`는 필요할 때만 CSR 인접 목록을 만듭니다.
2. **탐색** — `contact/surface.py`와 `penalty.py`가 메모리와 실행 순서를 관리합니다. `_surface_kernels.py`는 매번 첫 면의 첫 절점을 이동 기준점으로 삼아 상대 위치·속도로 이동 구간의 경계 상자를 만듭니다. 간격·반두께·반올림 여유를 더한 상자만 `float32` BVH에 넣습니다. 매 주기 갱신하며 128주기마다 또는 삭제 직후 제자리에서 재구축합니다. 삭제된 면은 원점에 접어 두고 탐색에서 건너뜁니다.
3. **투영과 조립** — `_projection.py`는 면 크기로 정규화한 국소 좌표에서 삼각형과 사각형의 최근접점을 배정도로 구합니다. `_penalty_kernels.py`는 법칙·마찰·정밀도별로 특화합니다. 현재 접촉력을 모두 조립한 뒤 합력으로 이동을 예측하고 접근하는 면을 다시 탐색해 시간 증분을 제한합니다. 탐색 순서와 무관하게 다음으로 작은 면 번호를 반복 선택하므로 후보 수에 제한이 없습니다. 후보가 많은 절점에서는 탐색 비용이 제곱으로 증가할 수 있습니다. 같은 평면의 공유 모서리·꼭짓점에서는 한 번만 조립하고 꺾인 면은 각각 유지합니다.
4. **삭제와 메모리** — `Idel=2`에서는 부모 요소의 활성 상태를 면에 반영하고 연결 요소를 모두 잃은 종속 절점을 제외합니다. 삭제 주기에는 커널이 상태 플래그를 보고 힘과 이력 갱신을 보류합니다. 활성 질량을 재조립한 뒤 새 질량으로 감쇠·접촉력·시간 증분을 한 번 계산합니다. `resources.py`는 Warp 1.20.1의 CUDA 트리 크기와 배열을 합산합니다. CPU 트리는 트리 절점당 4바이트 작습니다. 가장 큰 트리의 재구축 버퍼를 임시 메모리에 반영하고 장치별 정렬 작업 공간은 실행 여유 메모리에서 사용합니다.
5. **이동 예측과 강체벽** — 합력으로 구한 이동 속도의 두 끝값은 가속도와 접촉 전 속도 배열을 재사용합니다. 강체벽과 페널티 접촉을 함께 쓰면 절점마다 배정도 두 값(16바이트)을 추가합니다. `rwall.py`는 초기 관통과 속도에 따른 위치 보정의 상한을 구합니다. 양쪽 탐색 상자를 이만큼 넓히고 주면의 모든 꼭짓점에 대한 접근 한계에 반영합니다. 반력과 일은 시간 증분을 확정한 뒤에만 계산합니다.
6. **오류와 진단** — `_status.py`는 기존 요소 오류를 보존하고 동시에 발생한 접촉 오류 중 가장 큰 상태 코드(5~9, 11)를 선택합니다. 합력과 수직력·마찰력, 경계 시각의 반스텝별 힘, 강성과 감쇠 누적값, 마지막 주기를 포함한 접촉 일의 유한성을 디바이스에서 확인합니다. 명시한 인터페이스 번호는 중복을 거부하며 생략한 번호는 충돌 없이 배정합니다.

### TYPE1 단면과 재료별 계산

`ShellProperty.type1_integration`은 두께 적분 방식을 지정합니다. `/PROP/TYPE1`과 `/PROP/SHELL`은 표면을 포함하는 등간격 단면을 사용합니다. Python 기본값은 Gauss 적분입니다. 재료 방향을 따르는 평면응력 법칙에는 TYPE1을 적용할 수 없습니다. 기준축을 생략해도 재료축은 요소축과 다르게 회전할 수 있어 `Material.validate_section`에서 이 조합을 거부합니다.

`model/_shell_quadrature.py`가 위치와 힘·모멘트 가중치를 제공하고, BT·QEPH·TRI3 커널은 블록마다 적분 방식을 고정합니다. 같은 규칙을 쓰면 적분점 수가 달라도 한 블록에 넣을 수 있습니다. 기하와 질량 커널은 재료에 의존하지 않습니다. 적분 규칙은 기존 속성 배열과 이력을 사용합니다.

QEPH 단정도 블록은 연결표의 모서리 절점 번호를 초기화 때 한 번 안정 정렬합니다. 각 요소의 네 절점에 대해 순열 인덱스 한 개와 힘·모멘트 벡터 두 개를 장치에 둡니다. `ShellProperty.estimate_block_bytes`가 요소당 `4 × (4 + 2 × 12) = 112`바이트를 추가합니다. 1,200개 요소에서 134,400바이트입니다. 절점마다 한 스레드가 이전 블록의 하중과 활성 요소 기여분을 입력 순서로 배정도에서 더한 뒤 단정도로 저장합니다. 배정도 QEPH, BT와 TRI3에는 이 배열이 없습니다. 매 주기 호스트에 전달하는 값은 그대로입니다.

`MaterialLawSpec.membrane_speed`는 막 점성용 전파 속도만 제공합니다. `elastic_transverse_shear`는 횡전단을 면내 소성 복귀와 분리하며 `shell_trial_factors`는 증분 시작 시점의 항복 응력과 경화계수를 계산합니다. `FailureLawSpec.shell_in_plane_stress`를 선택하면 파손 계산에 면내 성분만 전달합니다. 저장 응력과 일에는 횡전단이 남습니다. `test_phase_c_infra.py`는 파이썬 이름의 유효 범위, 바인딩된 메서드와 사전 조회를 추적해 구체 재료 분기와 Warp 등록 옵션을 검사합니다.

### 2.4 M10 자기 접촉의 위상과 수명

[검증 매뉴얼](verification.md)에는 10k·100k 접촉면에서 실측한 상주량과 초기화 최대 할당량이 있습니다. 1M 수치는 아래 식에 따른 추정값입니다.

`io/rad/resolve.py`는 그룹 ID가 달라도 실제 절점 집합이 겹치면 `self_contact=True`를 설정합니다. Python에서는 직접 지정합니다. `model/contact.py`가 모든 부모를 검사하고 중복 면, 한 면 안의 반복 절점, 주인이 없는 면, 솔리드 자기 접촉을 거부합니다. 삼각형의 네 번째 슬롯 −1은 저장할 때만 쓰는 패딩입니다.

`ContactSurface`는 `ExtractedSurface.node_to_segments(N)`에서 받은 `excluded_csr_indptr`와 `excluded_csr_indices`를 한 번만 올립니다. 각 행에는 해당 절점을 꼭짓점으로 쓰는 면 번호만 오름차순으로 들어갑니다. 직접 연결 여부는 `incident()`가 판정합니다. 초기 단정도 검사, 근접 후보, 공유 모서리 중복 제거, 이동 구간 검사와 힘·마찰 조립이 이 판정을 공유합니다. 서로 겹치지 않는 인터페이스에서는 Warp가 이 경로를 컴파일할 때 제거합니다.

`_projection.py`는 현재 접선의 역기저로 형상함수 오차를 추정합니다. `_penalty_kernels.py`는 공유 경계 후보와 두 법선의 판정에 단정도 좌표의 반올림 범위를 반영합니다. 같은 절점은 한 번만 움직일 수 있으므로 양쪽 면의 기여를 합쳐 계산합니다. 접근 속도의 오차에는 배정도 연산 오차만 사용합니다.

삭제 플래그가 서면 첫 탐색은 힘과 이력을 건드리지 않습니다. `Solver._check_status_or_raise()`가 점질량부터 활성 질량과 회전 관성을 재조립하고 고립 절점을 정리합니다. `_contact_orchestrator.py`가 삭제 사실을 전달하면 `Idel=2`인 핸들러는 면의 활성 상태를 갱신한 뒤 고립된 종속 절점과 무효가 된 마찰 슬롯을 지웁니다. BVH를 재구축하고 새 질량으로 힘과 이력을 한 번 계산합니다. 후속 이동 예측은 증분만 제한합니다. CSR 번호는 바뀌지 않으며 주기별 호스트 판독은 시간 증분과 상태뿐입니다.

자기 접촉 인터페이스마다 전체 절점 수 N과 실제 꼭짓점 수 K에 대해 `8(N+1)+4K`바이트를 추가합니다. 모든 인터페이스가 공유하는 법선력과 마찰력은 각각 `wp.vec3d[N]`이며 두 배열의 합은 `48N`바이트입니다. 활성 구간 경계가 해석 중간에 있으면 직전 구간의 두 힘을 보관하기 위해 `48N`바이트를 더 씁니다. 단정도 모델의 증가는 배열 쌍마다 `24N`바이트입니다. 일반 증분에서는 첫 번째 `limit_contact_dt`에서, 경계에서는 `assemble_window_kick`에서 두 힘의 합을 한 번만 해석 정밀도로 변환합니다. 이동 예측 단계는 접촉력을 다시 더하지 않습니다. 질량, 접촉 강성, 강성·감쇠 합, 에너지와 충격량은 배정도입니다. 접촉면 수 F인 BVH의 임시 공간은 `52F+24`바이트이고, 여러 인터페이스와 초기 좌표 업로드 중 가장 큰 값만 반영합니다. 정렬 작업 공간과 드라이버 예약량은 별도입니다.

### 2.5 중첩 집중하중과 메모리 계획

`Solver`는 비어 있지 않은 하중을 곡선 ID로 묶고 사용 중인 곡선의 시간·배율을 한 번 복사합니다. `add_loads`가 장치에서 절점 외력을 배정도로 누적합니다. `resolve_loads`는 절점별 외력을 해석 정밀도로 한 번 반올림해 내력과 합하고, 외부 일 계산에도 그 외력을 그대로 전달합니다. 적분 전 비유한 합력, 적분 후 비유한 위치·속도 또는 외부 일은 `STATUS_LOAD_NUMERICS=10`으로 중단합니다. 요소와 접촉이 없는 하중 모델도 상태 버퍼를 확인합니다. 이때 별도의 시간 증분 판독은 없습니다.

하중 항목 L개와 실수 크기 f에 대해 장치 배열은 `(4+3f)L+24N`바이트입니다. 사용 곡선의 중복 없는 전체 표본 수를 K, 가장 큰 곡선별 묶음의 하중 항목 수를 G라 하면 호스트에는 스냅숏 `16K`, 절점 성분별 크기 상한 `24N`, 업로드용 배열 `(4+3f)G`바이트가 필요합니다. CUDA를 직접 선택해도 이 RAM을 별도로 확인합니다. CPU와 자동 전환 경로는 이 세 항을 장치 배열과 합산합니다. 최솟값과 최댓값만 읽어 곡선 전체의 절댓값 배열 생성을 피합니다.

운동에너지는 배정도에서 속도에 질량의 제곱근을 먼저 곱한 뒤 내적합니다. 에너지 기록 시 총합과 접촉 일 등을 반영한 수지의 유한성을 검사합니다. 기준 에너지가 0이 아니면 두 비율도 유한해야 합니다. CUDA의 총 메모리가 양수이고 가용량이 0이면 명시적 CUDA 실행을 거부하고 자동 선택에서 CUDA를 제외합니다. 메모리 정보가 없을 때는 기존 정책을 유지합니다.

[튜브 추적](m10_tube.md)은 시험용 출력에서만 절점·단면 배열을 읽습니다. `tests/m10_precontact.py`는 두 솔버의 축방향 변위를 같은 증분으로 차분합니다. 벽 충격량에는 반스텝 보간을 적용합니다.

`/ADMAS/0/id`는 지정한 절점 그룹의 각 절점에 질량을 더합니다. Starter의 질량 단위를 작업 단위로 바꾸며 그룹 전체에 나눌 질량을 지정하는 다른 형식은 거부합니다.

### 2.6 대칭 면 접촉의 소유권과 메모리

`io/rad/symmetric_contact.py`가 TYPE24·25의 각 카드와 기본값을 해석합니다. `model/contact.py`의 `resolve_contact_directions`는 서로소인 두 표면에서 두 방향을 만들고, 단일 면과 절점 그룹에서는 한 방향만 만듭니다. 양방향 탐색은 이미 추출한 두 표면을 서로 바꿔 씁니다. 접촉 핸들러를 만들 때와 메모리를 추정할 때는 각각 호출당 한 번만 `Model.nodes`를 읽어 좌표를 공유합니다.

`_contact_orchestrator.py`는 입력 인터페이스마다 핸들러를 하나씩 유지합니다. `contact/symmetric.py`의 두 탐색 방향은 각자 BVH를 가지고, 법선력·마찰력·시간 증분 버퍼를 공유합니다. 양쪽의 탄성 위치에너지는 인터페이스별 배정도 스칼라 한 개에 누적합니다. 힘을 계산한 다음 예측 속도로 다시 탐색할 때는 시간 증분만 제한합니다.

선택한 솔리드의 꼭짓점 집합이 같은 두 면은 둘레 순서가 반대일 때만 지웁니다. 세 부모가 만나는 면, 면적이 0인 면과 중복 입력은 거부합니다. CSR의 행은 절점이고 열은 그 절점을 부모에 포함한 면입니다. 따라서 얇은 육면체의 반대편 절점도 해당 면에서 제외합니다. 자기 부품의 다른 요소는 여전히 접촉할 수 있습니다. 단정도 초기 검사, 후보 탐색, 공통 꼭짓점과 변의 중복 제거, 힘과 증분 계산이 같은 배제 표를 사용합니다.

솔리드 면을 공유 변으로 묶어 그룹 번호를 장치에 올립니다. 각 후보의 거리 안에서 같은 그룹의 더 가까운 외피를 찾습니다. Warp 1.20.1의 CUDA BVH 탐색은 한 스레드에서 스택을 공유하므로 후보를 16개씩 가져온 다음 별도로 소유권을 검사합니다. 후보가 더 있으면 같은 트리에서 이미 처리한 수만큼 건너뛰고 계속합니다. 한 절점에서 접촉할 수 있는 면의 수에는 제한을 두지 않습니다.

한 방향의 전체 절점 수를 N, 종속 절점 수를 S, 주면 수를 F, 각 면의 부모 절점 수 합을 P, 해석 실수 크기를 f라 둡니다.

| 방향별 상주 배열 | 바이트 |
|---|---:|
| 연결·활성·면적·반두께·탐색 깊이·강성·경계 상자 | (44+4f)F |
| 부모 제외 CSR | 8(N+1)+4P |
| 변으로 연결된 솔리드 외피의 면별 그룹 번호 | 4F |
| 종속 절점과 양측 간격·종속 강성 | 4S+f(N+2S) |
| TYPE24 쉘 절점 법선 | 24N |
| 삭제 시 부모 대응과 절점 그룹의 초기 연결 수 | 8F, 절점 그룹을 쓰면 추가로 4S |
| CUDA BVH | 40(2F−1)+4F+116 |

절점 그룹에 연결된 외부 면이 G개이고 그 면의 꼭짓점 항목이 V개이면 연결·활성 배열과 꼭짓점 CSR에 `20G+8(N+1)+4V`바이트를 추가합니다. 이 표로 종속 절점에 실제로 연결된 면의 법선을 확인합니다. 연결된 면이 없는 절점 그룹은 빈 배열을 사용합니다. 어느 경우에도 두 번째 BVH는 만들지 않습니다. 쉘 삭제를 지원할 때는 연결된 면의 부모 대응·반두께·강성에 `(8+2f)G`바이트가 더 필요합니다. 삭제 직후에는 살아 있는 쉘의 최대 반두께와 평균 강성을 다시 구합니다.

CPU 트리는 방향당 4(2F−1)바이트 작습니다. 단정도 초기 비교에는 원래 좌표·간격·면별 탐색 깊이에 32N+8(S+F)바이트, TYPE24 쉘이면 원래 법선에 추가로 24N바이트가 필요합니다. 두 방향의 면을 모두 준비한 뒤 한 방향씩 접촉 소유권과 반력 방향을 검사하므로 이 값과 트리 작업 공간의 최댓값을 씁니다. 절점별 공유 배열과 이벤트 버퍼는 §2.4와 같습니다.

### 2.7 TYPE11 쉘 모서리 접촉

`io/rad/edge_contact.py`는 `/LINE/EDGE`에 나열한 쉘 표면을 합칩니다. `model/edge_contact.py`의 `resolve_edges()`는 각 선의 자유 경계를 추출한 뒤 원래 절점 번호로 모서리의 방향과 행 순서를 정합니다. 두 선에 같은 모서리가 있으면 한 행에 양쪽 소속을 함께 기록합니다. 장치 배열에는 절점과 요소의 내부 인덱스를 저장합니다.

초기 물성과 삭제 판정에는 서로 다른 연결 정보를 씁니다. 두께와 영률은 두 끝점을 모두 포함하는 쉘에서 구하므로 사각형의 대각선도 대상입니다. 반면 삭제를 추적할 때는 선택 범위 밖의 이웃 요소까지 검사하되, 두 끝점이 실제 모서리로 이어진 경우만 부모로 셉니다. 근거는 OpenCourant `starter/source/interfaces/inter3d1/i11coq.F:68–153`과 `engine/source/interfaces/interf/find_edge_inter.F:315–325,375–428,453–488`입니다.

OpenCourant `starter/source/model/sets/create_line_from_surface.F:62–71`과 `create_line_from_ext_surface_ext_all.F:91–155,191–219`에서 `IEXT=2`가 자유 경계를 추출합니다. 기본 분기 `IEXT=1`은 내부 모서리도 남깁니다. 네이티브 Starter가 각 입력에서 고른 분기는 출력의 충돌 후보 수만으로 판별할 수 없습니다.

`contact/edge.py`의 `EdgeContactHandler`는 인터페이스마다 BVH 하나로 두 선을 탐색합니다. `side`가 1이면 종속선, 2이면 주선, 3이면 양쪽에 속합니다. `active`에는 0 또는 1만 저장합니다.

1. **삭제와 탐색** — `Idel=2`에서는 모서리별 부모 목록을 CSR 형식으로 장치에 둡니다. 삭제 후 질량을 재조립하고 부모 중 하나라도 사라진 모서리를 즉시 비활성화합니다. 이 모서리의 경계 상자는 유한한 한 점으로 접고 새 모서리는 추가하지 않습니다. `_edge_pairs.py`는 공통 절점이 있는 쌍을 제외합니다. 두 방향이 모두 가능하면 모서리 번호가 작은 쪽을 종속측으로 정합니다.
2. **제거 판정** — 힘을 조립하기 전에 모든 후보에 대해 특이점과 최소 시간 증분 조건을 검사합니다. `_edge_cutoff.py`는 특이점과의 거리를 보상 연산으로 구합니다. `commit_cutoff`는 한 방향 쌍의 종속 모서리 또는 양방향 쌍의 두 모서리를 한꺼번에 제거합니다. 쌍의 강성은 이웃 쌍의 생존 여부에 영향을 받지 않습니다. `RunResult.contact_deactivations`에는 이 조건으로 제거한 수와 대표 모서리의 원래 끝점 번호를 기록합니다.
3. **힘과 이력** — `_edge_kernels.py`는 남은 쌍마다 힘·에너지·안정성 강성을 한 번씩 조립합니다. 증분 마찰이 있으면 각 스레드가 자기 행의 이전 접선력을 읽고 현재 접촉 중인 상대 모서리 번호와 접선력만 기록합니다. 양방향 쌍은 두 행에 반대 부호의 접선력을 저장합니다. 삭제되거나 분리된 상대의 이력은 양쪽에서 사라집니다. 네 칸이 모두 찬 행에 다섯 번째 접촉이 생기면 상태 5로 중단합니다.
4. **진단** — `min_distance`는 경계 상자가 겹치는 유효 후보의 최소 거리입니다. 후보가 없으면 무한대입니다. 실행 중 모서리가 붕괴하거나 법선을 정할 수 없으면 상태 11을 기록합니다. 같은 행의 나머지 후보도 확인하고 접촉 오류 중 가장 큰 코드를 남깁니다. 치명적인 접촉 오류를 확인한 이후에는 뒤따르는 인터페이스에서도 힘을 더하지 않습니다.

모서리 수를 E, 부모 참조 수를 L, 전체 절점 수를 N, 전체 요소 수를 B, 해석 실수의 바이트 수를 f라 둡니다. `resources.py`의 `_edge_bytes()`는 §2.4의 공용 절점 배열에 다음 저장량을 더합니다.

| TYPE11 인터페이스별 상주 배열 | 바이트 |
|---|---:|
| 끝점·소속·활성·반간격·강성·경계 상자 | (40+2f)E |
| 제거 표시와 제거 수·대표 모서리 번호 | 4E+8 |
| 탄성 위치에너지와 최소 거리 | 16 |
| `Idel=2`의 부모 CSR과 요소 활성 표 | 8(E+1)+4L+4B |
| `Iform=2`이고 마찰계수가 양수일 때 상대 모서리 번호와 접선력 | 4E(4+3f) |
| CUDA BVH | 40(2E−1)+4E+116 |

CPU 트리는 CUDA보다 4(2E−1)바이트 작습니다. CUDA의 BVH 재구축에는 임시 공간 52E+24바이트를 씁니다. 단정도 초기 검사에는 원래 좌표와 반간격을 위해 24N+8E바이트가 필요합니다. 트리 재구축과 초기 검사를 순차 실행하므로 메모리 계획에는 다른 인터페이스를 포함한 임시 공간의 최댓값을 반영합니다.

### 2.8 TYPE25 쉘 면과 자유 모서리

`symmetric_handler()`는 `edge_mode=1`이고 양쪽 모두 쉘인 경우 `ShellContactHandler`를 생성합니다. 두 표면은 주면과 종속면 순으로 하나의 표에 합치며, 자기 접촉에서는 한 번만 저장합니다. 한쪽이 솔리드이면 기존 부호 있는 면 투영을 유지하고 쉘 쪽만 모서리 표에 넣습니다. 한 표면 안에서 쉘과 솔리드를 섞거나 선택 절점에 연결된 쉘을 누락하면 입력을 거부합니다.

`model/shell_edges.py`는 삼각형과 사각형의 모든 둘레 모서리에 내부 번호를 부여합니다. 호스트 모듈 `_shell_edges.py`가 각 면의 모서리 번호와 역방향 부모 목록(CSR)을 장치에 할당합니다. `Idel=2`이면 삭제 후 질량 재조립을 마친 다음 `sync_owners()`로 부모 상태를 갱신합니다. `_shell_components.py`의 `_refresh_boundary` 커널은 살아 있는 부모가 하나 이상이면 `edge_active=1`, 정확히 하나이면 `edge_free=1`로 설정합니다. 부모가 둘에서 하나로 줄면 남은 쉘의 반두께와 강성을 사용합니다. 이후 BVH를 다시 구성하고 접촉력을 한 번 계산합니다. `Idel=0/1000`에서는 초기 연결을 유지합니다.

`_shell_components.py`는 초기 절점별 CSR에서 연결 영역 번호와 면 수를 한 번 구해 장치의 `labels`와 `sizes`에 보관합니다. 면 삭제 후에도 두 배열을 유지해 적분 방향과 가중치가 바뀌지 않도록 합니다. 실제 접촉 후보와 최대 에너지 비교에서는 삭제된 면을 제외합니다.

하나의 면 경계 상자가 면 내부와 모든 모서리의 이동을 감쌉니다. `_shell_projection.py`는 양쪽 면의 꼭짓점에서 공통 원점을 뺀 뒤 중심과 선분을 구성합니다. 첫 순회에서 양방향 꼭짓점·중심 투영과 선분 쌍의 최단 거리를 구합니다. 두 번째 순회에서 상대 면의 변이나 꼭짓점에 투영된 꼭짓점이 인접한 변을 따라 이동해 거리를 줄일 수 있으면 우선순위를 낮춥니다. 중심과 꼭짓점을 잇는 선분에서 이웃 삼각형 어느 쪽으로든 이동해 거리를 줄일 수 있으면 해당 투영을 제외합니다.

볼록한 평면 사각형에서는 원래 꼭짓점이나 중심마다 면내 거리가 가장 작은 투영점 하나를 고릅니다. 뒤틀리거나 오목한 사각형에서는 최대 네 개의 투영점 좌표를 국소 변수에 저장해 서로 다른 최단점을 보존합니다. 자유 모서리 쌍은 양쪽 면 안쪽과 끝점에서 이어지는 다른 변을 따라 거리가 줄어들지 않아야 모서리 우선순위와 마찰 이력을 얻습니다.

최단 거리 허용오차 안에서 우선순위가 가장 높은 후보마다 보간 가중치와 단위 분리 벡터를 곱한 뒤 절점별로 평균합니다. 탄성력과 감쇠력에는 이 기울기를 그대로 씁니다. 법선 방향과 무관하게 최단 거리를 이루는 모든 유효 자유 모서리 쌍을 국소 비트 마스크 `edge_mask`에 표시합니다.

`_shell_partition.py`는 BVH에서 후보를 16개씩 가져온 뒤 각 적분 면에 대해 상대 영역의 최대 탄성에너지를 찾습니다. 한 스레드가 두 탐색의 스택을 동시에 사용하지 않습니다. `_shell_separation.py`는 공유 변을 포함한 삼각형 전체의 거리 하한을 별도로 계산합니다.

단정도 초기 검사는 하중이 없는 후보도 변환 전후 분리축의 내적이 양수인지 확인합니다. 하중이 있는 후보는 원래 좌표·반두께·강성과 장치에 저장한 값으로 관입량, 강성, 평균 분리 방향과 그 단위축, 절점별 기울기, 보간 가중치 및 적분 비율을 대조합니다. 마찰을 사용하면 이력을 기록할 `edge_mask`도 비트 단위로 같아야 합니다. 마스크는 면 쌍당 최대 16비트이며 마스크와 기울기에 별도 장치 배열을 할당하지 않습니다. 양의 거리에서 방향이 상쇄되면 상태 11로 중단합니다.

`_shell_kernels.py`는 공통 기준 속도를 뺀 각 절점 속도와 그 절점의 기울기를 배정도로 내적해 법선 감쇠에 쓸 거리 변화율을 구합니다. 분리 검사와 미끄럼 속도 계산에만 별도의 단위축을 씁니다. `_shell_response()`는 법선 합력의 크기로 마찰력을 제한합니다.

`_shell_kernels.py`는 현재 점성 마찰력을 마스크에 표시한 쌍에 균등하게 나누어 기록합니다. 자기 접촉에서는 작은 내부 모서리 번호를 행으로 쓰고, 두 표면이면 종속 모서리가 행입니다. 두 경우 모두 양쪽 모서리의 접촉 수를 세어 어느 한쪽이라도 다섯 번째 상대를 만나면 상태 5로 중단합니다. 이동 예측에서는 이력을 변경하지 않습니다.

면 수 F, 모서리 수 E, 부모 참조 수 L, 실수 크기 f바이트일 때 기존 면 표와 BVH에 더하는 모서리 표는 (24+2f)E+16F+4L+8바이트입니다. 두 쉘의 통합 접촉에서는 연결 영역 번호와 면 수에 8F바이트를 더합니다. 점성 마찰을 쓰면 접촉 수와 상대 번호·배정도 접선력 네 칸에 116E바이트를 더합니다. 탄성에너지와 최소 거리에 16바이트, 단정도 초기 검사에 임시로 24N+16F바이트를 씁니다. BVH 재구축 임시 공간은 52F+24바이트이며 초기 검사와 겹치지 않습니다.

## 3. 30줄 확장 레시피 (Extension Recipes)

### 3.1 새 구성 방정식 추가
1. `miniexp/model/`에 `@dataclass class MyMaterial(Material)`을 추가합니다. `LAW_STATE_COLS`에 전체 이력 열 수, `LAW_PLASTIC_STATE_COLS`에 공통 소성 파손 기준에 제공하는 열 수(Hill은 3, LAW25는 0)를 등록합니다. 보조 테이블이 있으면 `estimate_material_table_bytes()`에도 반영합니다.
2. `miniexp/materials/lawXX_name.py`에 `make_lawXX_spec(prec: Precision) -> MaterialLawSpec` 구현 (`@functools.lru_cache(maxsize=4)`). J2 탄소성이라면 `make_j2_update(prec, Params, eval_yield)`를 재사용하고 `n_plastic_state=3`을 명시합니다.
3. `miniexp/materials/__init__.py`의 레지스트리에 등록하고 `Model`의 요소·파손 호환성을 검증합니다. 쉘 전용 법칙은 §2.1의 계약을 따르며 현재 솔리드와 QEPH 조합을 거부합니다.

### 3.2 새 파손 기준 추가
1. `miniexp/model/materials.py`에 `FailureModel` 하위 데이터클래스 추가, `_validate_failure_state_cols`에 필요 상태 열 수 등록.
2. `miniexp/materials/failure.py`에 `FailureLawSpec` 팩토리 작성 후 `FAILURE_FACTORIES`에 등록.

### 3.3 새 요소 패밀리 추가
1. `model/properties.py`에 절점 수와 §2.2의 단면 계약을 구현하고, `miniexp/elements/<elem>.py`에 `ElementHandler`를 구현합니다.
   - 핸들러의 클래스 속성은 `elem_type`, `nodes_per_elem`입니다. 회전 자유도는 단면이 결정하며 `block.has_rotational_dofs`로 조회합니다.
   - 메서드: `estimate_block_bytes`, `init_block`(무상태 유지!), `assemble_mass`, `reassemble_active_mass`, `launch_internal_forces`, `extract_cell_fields`
2. `miniexp/elements/__init__.py`의 `_load_default_handlers()`에 등록.
3. `miniexp/io/vtk.py`의 `VTK_CELL_TYPES`에 셀 코드를 등록합니다. 2절점 선 요소의 코드는 3입니다.

### 3.4 새 Radioss `.rad` 키워드 추가
1. 모든 행 파싱은 반드시 `miniexp/io/rad/cards.py`의 `_parse_row_floats`, `_parse_row_ints`, `_parse_mixed_row`만 사용합니다.
2. 미지원 옵션·플래그는 침묵 무시하지 말고 즉시 `ValueError`로 거부합니다.
3. 단위 환산이 필요한 물성·하중을 `miniexp/io/rad/unit_scale.py`의 `_apply_unit_scale()`에 추가합니다.

---

## 4. 품질 검증 및 멀티에이전트 워크플로

- 전체 테스트: `.venv\Scripts\python.exe -m pytest -v -s tests/`
- 스케일링 벤치마크: `.venv\Scripts\python.exe examples\bench_scaling.py --sizes 200,1000 --cycles 40`
- 매뉴얼 빌드: `.venv\Scripts\python.exe docs\build_manual.py`
- 이식형 아키텍처 자문관: `.agents/agents/fem-architecture-advisor/` (Antigravity `Gemini Carbon High`) 및 `.codex/agents/fem_architecture_advisor.toml` (Codex `gpt-6.3-astra xhigh`).
- **원격 OpenClaw 연동 메모 (선택)**: 로컬 Windows 노드(`home-pc`)가 원격 OpenClaw 게이트웨이에 연결되어 있을 때, CLI 설정에 `gateway.mode=remote`, `gateway.remote.url=ws://<HOST>:18789`, `gateway.remote.token=<TOKEN>`을 한 번 등록하면 `openclaw agent` 및 `openclaw health`로 원격 비서(영구 메모리·텔레그램 허브)와 연결할 수 있습니다. (토큰·인증 정보는 절대 저장소에 커밋하지 않습니다.)
