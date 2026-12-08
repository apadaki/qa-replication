/* Keep one hardware thread busy with PAUSE, so that the scheduler places
   other processes elsewhere, while taking few execution resources from the
   SMT sibling that times the searches. */
#include <immintrin.h>
int main(void) { for (;;) _mm_pause(); }
