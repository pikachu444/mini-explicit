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
        -> contact/      (강체벽, 향후 penalty/self/tied 접촉)
          -> resources.py (Warp-free 바이트 추정 + 실시간 VRAM/RAM 실행 계획)
            -> solver.py (RESOL 시간적분 & OutputSink 프로토콜; io 임포트 0건)
              -> io/     (VtkWriter, units.py, Radioss/LS-DYNA 리더)
```

### 반드시 유지해야 하는 성능 불변식
1. **디바이스 상주 핫 루프**: 매 사이클 Host↔Device 전송은 스칼라 `dt_min_buf[0]` 및 `status_buf[4]`로 제한합니다.
2. **요소 커널 내 무분기 실행**: `(elem_type, law_type, failure_type, precision)` 단위로 `ElementBlock`을 묶고, Warp 클로저 캡처 + `functools.lru_cache`로 특화합니다.
3. **Warp 모듈 제약**: `@wp.kernel`, `@wp.func`, `@wp.struct`가 있는 파일에는 절대 `from __future__ import annotations`를 쓰지 않습니다.

---

## 2. 모듈 맵 및 메모리 설계

- **`miniexp/model/`**: `core.py`(`Model`), `materials.py`(재료·커브·파손 IR), `entities.py`(`Property`/`SolidProperty`, `ElementBlock`, BC/하중/강체벽), `history.py`(`EnergyRecord`/`EnergyHistory`). Warp 없이 임포트 가능.
- **`miniexp/solver.py`**: `OutputSink` 프로토콜(`write_frame`, `finalize`)만 알고 있으며, `miniexp/__init__.py`가 `VtkWriter` 기본 팩토리를 등록해 `solver -> io` 역방향 의존을 완전히 제거했습니다.
- **`miniexp/resources.py`**: 모델 바이트 추정(`estimate_model_memory`)과 OS 가용 RAM 조회(`query_host_memory`)는 Warp 없이 동작합니다. `Solver.__init__`은 `model.build_element_blocks()`를 먼저 호출한 뒤 `plan_execution()`을 실행해 GPU 여유 VRAM(기본 버퍼 `15%`)을 점검합니다.
  - **정밀도 비타협 원칙**: `device="auto"`에서 VRAM이 부족하면 `float64`를 유지한 채 CPU RAM으로 폴백하며(`ResourceWarning`), 명시적 `device="cuda:0"` 지정 시에는 즉시 `MemoryError`를 발생시킵니다.
- **`miniexp/elements/hex8.py`**: 전역 싱글턴 `Hex8Handler`는 상태를 보유하지 않습니다(임시 초기화 좌표 `x0_f64_dev`는 `Solver.__init__`에서 1회만 생성해 공유하고 `assemble_mass` 직후 해제).
- **`miniexp/io/units.py`**: 상용 OpenRadioss/LS-DYNA 단위계 환산표(`unit_code.F` 접두사 + `t`/`tonne`/`in`/`ft`). 모호한 토큰(`ton`, `KG`)은 `ValueError`로 명시 거부합니다.

---

## 3. 30줄 확장 레시피 (Extension Recipes)

### 3.1 새 구성 방정식 추가
1. `miniexp/model/materials.py`에 `@dataclass class MyMaterial(Material)` 추가 (`law_type = "lawXX_name"`), `LAW_PLASTIC_STATE_COLS`에 `n_state` 등록.
2. `miniexp/materials/lawXX_name.py`에 `make_lawXX_spec(prec: Precision) -> MaterialLawSpec` 구현 (`@functools.lru_cache(maxsize=4)`). J2 탄소성이라면 `make_j2_update(prec, Params, eval_yield)`를 재사용합니다.
3. `miniexp/materials/__init__.py`의 레지스트리에 등록하면 모든 기존 요소 핸들러·파손 기준과 자동 조합됩니다.

### 3.2 새 파손 기준 추가
1. `miniexp/model/materials.py`에 `FailureModel` 하위 데이터클래스 추가, `_validate_failure_state_cols`에 필요 상태 열 수 등록.
2. `miniexp/materials/failure.py`에 `FailureLawSpec` 팩토리 작성 후 `FAILURE_FACTORIES`에 등록.

### 3.3 새 요소 패밀리 추가 (예: M4 `tet4`, M6 `shell4`)
1. `miniexp/elements/<elem>.py`에 `ElementHandler` 프로토콜 구현:
   - 클래스 속성: `elem_type`, `nodes_per_elem`, `has_rotational_dofs`
   - 메서드: `estimate_block_bytes`, `init_block`(무상태 유지!), `assemble_mass`, `reassemble_active_mass`, `launch_internal_forces`, `extract_cell_fields`
2. `miniexp/elements/__init__.py`의 `_load_default_handlers()`에 등록.
3. `miniexp/io/vtk.py`의 `VTK_CELL_TYPES`에 VTK 셀 타입 코드 확인(이미 `tet4: 10`, `shell4: 9`, `hex8: 12` 준비됨).

### 3.4 새 Radioss `.rad` 키워드 추가
1. 모든 행 파싱은 반드시 `miniexp/io/rad/cards.py`의 `_parse_row_floats`, `_parse_row_ints`, `_parse_mixed_row`만 사용합니다.
2. 미지원 옵션·플래그는 침묵 무시하지 말고 즉시 `ValueError`로 거부합니다.
3. 단위 환산이 필요한 물성/하중은 `miniexp/io/rad/starter.py`의 `_apply_unit_scale()`에 추가합니다.

---

## 4. 품질 검증 및 멀티에이전트 워크플로

- 전체 테스트: `.venv\Scripts\python.exe -m pytest -v -s tests/`
- 스케일링 벤치마크: `.venv\Scripts\python.exe examples\bench_scaling.py --sizes 200,1000 --cycles 40`
- 매뉴얼 빌드: `.venv\Scripts\python.exe docs\build_manual.py`
- 이식형 아키텍처 자문관: `.agents/agents/fem-architecture-advisor/` (Antigravity `Gemini Carbon High`) 및 `.codex/agents/fem_architecture_advisor.toml` (Codex `gpt-6.3-astra xhigh`).
- **원격 OpenClaw 연동 메모 (선택)**: 로컬 Windows 노드(`home-pc`)가 원격 OpenClaw 게이트웨이에 연결되어 있을 때, CLI 설정에 `gateway.mode=remote`, `gateway.remote.url=ws://<HOST>:18789`, `gateway.remote.token=<TOKEN>`을 한 번 등록하면 `openclaw agent` 및 `openclaw health`로 원격 비서(영구 메모리·텔레그램 허브)와 연결할 수 있습니다. (토큰·인증 정보는 절대 저장소에 커밋하지 않습니다.)
