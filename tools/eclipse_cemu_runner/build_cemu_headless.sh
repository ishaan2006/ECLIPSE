#!/usr/bin/env bash
# Clone CEmu at the pinned commit, apply the ECLIPSE dump-ram patch, and build cemu-headless.
# Output: third_party/CEmu/tests/autotester/cemu-headless (third_party/ is gitignored).
set -euo pipefail

PINNED_CEMU_COMMIT="430510c539cce0886b60fd51c8ff1b8d0709c2f9"
REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CEMU_SOURCE_DIRECTORY="${REPOSITORY_ROOT}/third_party/CEmu"
PATCH_FILE="${REPOSITORY_ROOT}/tools/eclipse_cemu_runner/patches/0001-headless-dump-ram.patch"

if [ ! -d "${CEMU_SOURCE_DIRECTORY}/.git" ]; then
    git clone --depth 1 https://github.com/CE-Programming/CEmu "${CEMU_SOURCE_DIRECTORY}"
fi

ACTUAL_CEMU_COMMIT="$(git -C "${CEMU_SOURCE_DIRECTORY}" rev-parse HEAD)"
if [ "${ACTUAL_CEMU_COMMIT}" != "${PINNED_CEMU_COMMIT}" ]; then
    echo "CEmu checkout is ${ACTUAL_CEMU_COMMIT}, expected pinned ${PINNED_CEMU_COMMIT}" >&2
    exit 1
fi

if git -C "${CEMU_SOURCE_DIRECTORY}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "patch already applied: ${PATCH_FILE}"
else
    git -C "${CEMU_SOURCE_DIRECTORY}" apply --check "${PATCH_FILE}"
    git -C "${CEMU_SOURCE_DIRECTORY}" apply "${PATCH_FILE}"
    echo "patch applied: ${PATCH_FILE}"
fi

make -C "${CEMU_SOURCE_DIRECTORY}/tests/autotester" -j8 cemu-headless
echo "built ${CEMU_SOURCE_DIRECTORY}/tests/autotester/cemu-headless at ${PINNED_CEMU_COMMIT}"
