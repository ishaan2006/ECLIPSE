/* calc/infer_stage3_chat/src/stage3_cas.h
   ECLIPSE computed CAS: every answer is derived by rules on exact expression trees (no answer tables).
   Shared by the calculator program and the host tools (compiled into a shared library for ctypes). */
#ifndef STAGE3_CAS_H
#define STAGE3_CAS_H

#include <stdbool.h>
#include <stdint.h>

/* Runs one CAS command ("int x^2", "solve x^2=4", "lim sin(x)/x,0", ...) or simplifies a bare expression.
   Returns false when the text is not something the CAS handles (the caller then tries its other tools).
   Otherwise writes the answer, or a short error message, to out and returns true. */
bool stage3_cas_command(const char *text, char *out, uint8_t max_out);

/* Exact part of the last successful answer (without the decimal approximation), for `ans`. "" after a failure. */
const char *stage3_cas_last_exact(void);

/* Short description of the rule that produced the last answer, for STEP mode ("" when none). */
const char *stage3_cas_last_method(void);


#endif /* STAGE3_CAS_H */
