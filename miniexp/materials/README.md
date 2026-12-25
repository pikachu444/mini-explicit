# 새 재료 법칙 추가 절차

1. `miniexp/materials/lawXX_<name>.py` 파일을 만들고 머리말에 지배방정식, 상태 변수 인덱스(`n_state`), 일관 단위계 기준 파라미터 표(예: SI), OpenCourant 법칙 번호/원본 경로를 적습니다.
   - Warp 규약: `@wp.kernel`/`@wp.func`/`@wp.struct`를 정의하는 모듈에서는 `from __future__ import annotations`를 **절대 사용하지 않고**, 모듈 상단에 `wp.set_module_options({"fuse_fp": False})`를 선언합니다.
2. `miniexp/model/materials.py`에 대응하는 `Material` dataclass를 추가하고, `LAW_PLASTIC_STATE_COLS`에 해당 `law_type`의 상태 변수 열 수를 등록합니다(파손 모델 추가 시 `FAILURE_STATE_COLS`에도 등록). 필요하면 `miniexp/model/__init__.py`에서 재내보냅니다.
3. `make_lawXX_spec(prec)` 함수를 구현해 `MaterialLawSpec`(`miniexp/materials/base.py`)을 반환합니다:
   - `law_type`, `n_state`, `param_struct`, `pack_params(m)`, `@wp.func update_stress`, `@wp.func sound_speed`, `@wp.func tangent_shear`
   - 테이블/CSR 기반 법칙은 선택 필드 `pack_block_params(materials, device, prec)`를 함께 제공합니다.
4. 커널 내부 분기를 피하기 위해 `update_stress`는 단일 법칙 수식만 계산하고, `miniexp/materials/__init__.py`의 `MATERIAL_FACTORIES` 레지스트리에 등록합니다.
5. `tests/`에 단일 요소 해석해 테스트(오차 1% 이내)를 추가해 CPU·GPU 및 `float64`/`float32` 모두 통과시킵니다.
