# 새 재료 법칙 추가 절차

1. `miniexp/materials/lawXX_<name>.py` 파일을 만들고 머리말에 지배방정식, 상태 변수 인덱스(`n_state`), 일관 단위계 기준 파라미터 표(예: SI), OpenCourant 법칙 번호/원본 경로를 적습니다.
   - `@wp.kernel`/`@wp.func`/`@wp.struct`를 정의하는 모듈에서는 `from __future__ import annotations`를 **절대 사용하지 않고**, 모듈 상단에 `wp.set_module_options({"fuse_fp": False, "enable_backward": False})`를 선언합니다. 커널 클로저에는 `@wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})`를 사용합니다.
2. `model/material_base.py`의 `Material`을 상속해 `model/materials.py` 또는 쉘 전용 `model/shell_materials.py`에 dataclass를 추가합니다. `LAW_STATE_COLS`에는 전체 상태 열 수, `LAW_PLASTIC_STATE_COLS`에는 공통 소성 파손 기준에 제공하는 열 수를 등록합니다. 새 파손 모델은 `FAILURE_STATE_COLS`에도 등록합니다.
3. `make_lawXX_spec(prec)` 함수를 구현해 `MaterialLawSpec`(`miniexp/materials/base.py`)을 반환합니다:
   - `law_type`, `n_state`, `param_struct`, `pack_params(m)`, `@wp.func update_stress`, `@wp.func sound_speed`, `@wp.func tangent_shear`
   - 테이블/CSR 기반 법칙은 선택 필드 `pack_block_params(materials, device, prec)`를 함께 제공합니다.
   - `is_plane_stress=True`는 재료축에서 직접 `σzz=0`을 만족하는 쉘 전용 법칙입니다. `LAW32`·`LAW43`·`LAW25`처럼 `PLANE_STRESS_LAWS`에도 등록하고 요소·적층·파손 조합을 검증합니다. BT와 C0 쉘은 이 경우 3D 평면응력 secant 반복을 생략합니다.
4. 커널 내부 분기를 피하기 위해 `update_stress`는 단일 법칙 수식만 계산하고, `miniexp/materials/__init__.py`의 `MATERIAL_FACTORIES` 레지스트리에 등록합니다.
5. `tests/`에 단일 요소 해석해 테스트(오차 1% 이내)를 추가해 CPU·GPU 및 `float64`/`float32` 모두 통과시킵니다.
