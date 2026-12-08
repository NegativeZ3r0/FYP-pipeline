#ifndef PACKET_PARSER_H
#define PACKET_PARSER_H

#include <stddef.h>

#define MAX_HEADER_LEN 64

typedef struct {
    char header[MAX_HEADER_LEN];
    size_t payload_len;
    unsigned char *payload;
} PacketContext;

int parse_header(const char *input, char *out_buf, size_t out_size);
int process_packet(PacketContext *ctx);

#endif /* PACKET_PARSER_H */
