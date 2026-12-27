#ifndef RWKV7_PROTOCOL_H
#define RWKV7_PROTOCOL_H

/*
 * Backend control command sent by the RWKV output frontend to end the reply
 * being generated. It is outside the shared UDSCmdType values so the common
 * wire protocol is unchanged; the backend ignores it while idle.
 */
#define RWKV7_CMD_STOP_REPLY 0x100u

#endif
