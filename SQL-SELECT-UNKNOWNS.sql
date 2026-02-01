SELECT su.safety_distance,
       su.vertical_safety_distance,
       su.group_id,
       sg.mount_height,
       sg.mount_direction,
       t.provider_telekom,
       t.provider_vodafone,
       t.provider_telefonica,
       t.provider_1und1
FROM sending_units AS su
INNER JOIN sending_unit_groups AS sg
    ON su.group_id = sg.group_id
INNER JOIN towers AS t
    ON sg.tower_fid = t.fid
WHERE NOT ((t.provider_1und1 AND NOT t.provider_telefonica AND NOT t.provider_vodafone AND NOT t.provider_telekom)
    OR (t.provider_telefonica AND NOT t.provider_1und1 AND NOT t.provider_vodafone AND NOT t.provider_telekom)
    OR (t.provider_vodafone AND NOT t.provider_1und1 AND NOT t.provider_telefonica AND NOT t.provider_telekom)
    OR (t.provider_telekom AND NOT t.provider_1und1 AND NOT t.provider_telefonica AND NOT t.provider_vodafone)); 