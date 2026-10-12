#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include "shm_ipc_protocol.h"

int setup_uds_server(const char* socket_path) {
    // Switched to SOCK_DGRAM
    int sock = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (sock < 0) {
        perror("socket failed");
        return -1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, socket_path, sizeof(addr.sun_path) - 1);

    unlink(socket_path);

    if (bind(sock, (struct sockaddr*)&addr, sizeof(addr)) == -1) {
        perror("bind failed");
        close(sock);
        return -1;
    }

    // listen() is not used for SOCK_DGRAM
    return sock;
}

int server_receive_frame(int sock, UDSControlFrame* frame) {
    // Reads directly from the bound server socket. 
    // Boundaries are natively preserved; one recv() = one complete datagram frame.
    return recv(sock, frame, sizeof(UDSControlFrame), 0);
}
