#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include "shm_ipc_protocol.h"

int connect_uds(const char* socket_path) {
    // Switched to SOCK_DGRAM for strict message boundaries
    int sock = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (sock < 0) {
        perror("socket failed");
        return -1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, socket_path, sizeof(addr.sun_path) - 1);

    // connect() on a datagram socket sets the default destination for send()
    if (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) == -1) {
        perror("connect failed");
        close(sock);
        return -1;
    }
    
    return sock;
}

int send_control_frame(int sock, const UDSControlFrame* frame) {
    // Guaranteed to send exactly sizeof(UDSControlFrame) as one atomic datagram
    return send(sock, frame, sizeof(UDSControlFrame), 0);
}

int receive_control_frame(int sock, UDSControlFrame* frame) {
    return recv(sock, frame, sizeof(UDSControlFrame), 0);
}
