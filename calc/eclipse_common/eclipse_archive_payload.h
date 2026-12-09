/* calc/eclipse_common/eclipse_archive_payload.h
   Finds the payload of an archived AppVar (shared by every calculator program that reads archived weights or tables). */
#ifndef ECLIPSE_ARCHIVE_PAYLOAD_H
#define ECLIPSE_ARCHIVE_PAYLOAD_H
#include <stdbool.h>
#include <stdint.h>

/* Returns false when the AppVar is missing. On success *payload_out points at the first payload byte. */
bool find_archived_appvar_payload(const char *appvar_name, const volatile uint8_t **payload_out);

#endif
