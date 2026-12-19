#pragma once
#include "Common.h"
#include <metal_raytracing>
using namespace raytracing;
inline float castCoast(primitive_acceleration_structure coast,float3 origin,float3 dir,float dist,bool any){
    intersector<triangle_data> is;
    is.assume_geometry_type(geometry_type::triangle);
    is.accept_any_intersection(any);
    ray r(origin,dir,.018f,dist);
    auto hit=is.intersect(r,coast);
    return hit.type==intersection_type::none ? dist : hit.distance;
}
