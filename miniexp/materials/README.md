# 새 재료 법칙 추가 절차

1. `miniexp/materials/lawXX_<name>.py` 파일을 만들고 머리말에 지배방정식, 파라미터 표, OpenCourant 법칙 번호/원본 경로를 적습니다.
2. `model.py`에 대응하는 `Material` dataclass를 추가합니다.
3. `make_lawXX_spec(prec)` 함수를 구현해 파라미터 `wp.struct`, `N_STATE`, `pack_params(mat, prec)`, `@wp.func update_stress`, `@wp.func sound_speed`, `@wp.func tangent_shear`를 반환합니다.
4. 커널 내부 분기를 피하기 위해 `update_stress`는 단일 법칙 수식만 계산하고, `miniexp/materials/__init__.py`의 `MATERIAL_SPECS` 레지스트리에 등록합니다.
5. `tests/`에 단일 요소 해석해 테스트(오차 1% 이내)를 추가해 CPU·GPU 모두 통과시킵니다.
