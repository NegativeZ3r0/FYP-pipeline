#include "packet_parser.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Vulnerable function 1: Stack buffer overflow via unbounded strcpy (CWE-787) */
int parse_header(const char *input, char *out_buf, size_t out_size) {
    char buf[MAX_HEADER_LEN];
    if (input == NULL || out_buf == NULL || out_size == 0) {
        return -1;
    }
    strcpy(buf, input);
    snprintf(out_buf, out_size, "%s", buf);
    return 0;
}

/* Vulnerable function 2: Potential NULL pointer dereference (CWE-476) */
int process_packet(PacketContext *ctx) {
    size_t len = ctx->payload_len;
    if (len > 4096) {
        return -1;
    }
    return (int)len;
}
