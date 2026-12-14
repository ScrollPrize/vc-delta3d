#ifndef VC_NG_SCREEN_H
#define VC_NG_SCREEN_H
#include <stddef.h>
#include <stdint.h>
#include "ng_geometry.h"
/* Fixed-grid occupancy. Caller provides x*y*z/64 bytes. */
size_t vc_ng_zero_scan(const uint8_t *source, ng_geometry geometry,
                       uint8_t *empty);
void vc_ng_zero_mask(ng_geometry geometry, const uint8_t *empty,
                     uint8_t *mask);
/* Eight distributed 16^3 interiors, packed into one 32^3 screen. Empty
 * interiors are relocated deterministically using the occupancy scan. */
int vc_ng_screen_proxy(const uint8_t *source, ng_geometry geometry,
                        const uint8_t *empty, uint8_t *proxy);
#endif
