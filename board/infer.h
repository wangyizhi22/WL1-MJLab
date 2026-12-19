#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* Input in network order (already normalized), output in simulator order:
 * left wheel Nm, left joint rad/s, right wheel Nm, right joint rad/s.
 * These are NOT PWM outputs. Return 0 on invalid input/output. */
int wl1_infer(const float obs[12], float out[4]);
#ifdef __cplusplus
}
#endif
