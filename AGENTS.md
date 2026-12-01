# AGENTS.md (SAMURAI)

이 파일은 `GB_workspace/AGENTS.md`의 공통 규칙 중 **GPU 사용 규칙만 SAMURAI 프로젝트에서 덮어쓴다.** 나머지 규칙(데이터셋 저장, tmux 실행, conda, GitHub 등)은 상위 `AGENTS.md`를 그대로 따른다.

## GPU 사용 규칙 (상위 규칙 대체)

- **이 프로젝트(SAMURAI)의 실험은 항상 GPU 2번만 사용한다.** (상위 규칙의 GPU 3번 대신)
- GPU를 사용하는 모든 명령(학습, 추론, 테스트, 스크립트)은 `CUDA_VISIBLE_DEVICES=2`를 지정해서 실행한다.

  ```bash
  CUDA_VISIBLE_DEVICES=2 python scripts/main_inference.py
  ```

- 코드에서 디바이스를 지정할 때는 `CUDA_VISIBLE_DEVICES=2` 하의 `cuda`(논리 번호 `cuda:0` = 물리 GPU 2번)만 사용한다. (`scripts/demo.py` 등의 `device="cuda:0"`은 그대로 둔다.)
- 다른 GPU(2번 외 전부)를 사용하거나, 멀티 GPU(`DataParallel`, `DistributedDataParallel` 등)로 확장하지 않는다.
- 사용자가 명시적으로 허용한 경우에만 이 규칙의 예외를 둔다.
