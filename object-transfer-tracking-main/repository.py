
import pandas as pd

from database import get_connection


def query(sql, params=()):

    conn = get_connection()

    try:

        return pd.read_sql_query(
            sql,
            conn,
            params=params
        )

    finally:

        conn.close()


def get_analyses():

    return query("""
        SELECT
            a.*,

            (
                SELECT COUNT(*)
                FROM persons p
                WHERE p.analysis_id = a.id
            ) AS known_person_tracks,

            (
                SELECT COUNT(*)
                FROM objects o
                WHERE o.analysis_id = a.id
            ) AS object_tracks,

            (
                SELECT COUNT(*)
                FROM transfer_events e
                JOIN objects o
                    ON e.object_id = o.id
                WHERE o.analysis_id = a.id
                AND e.event_type = 'transfer'
            ) AS transfers

        FROM analyses a
        ORDER BY a.id DESC
    """)


def get_objects(analysis_id):

    return query("""
        SELECT
            id,
            track_id,
            class_name,
            first_seen,
            last_seen
        FROM objects
        WHERE analysis_id = ?
        ORDER BY track_id
    """, (analysis_id,))


def get_events(analysis_id):

    return query("""
        SELECT
            e.id,
            o.track_id AS object_id,
            o.class_name AS object_class,
            e.event_type,
            p1.track_id AS from_person,
            p2.track_id AS to_person,
            e.timestamp,
            e.confirmed_at

        FROM transfer_events e

        JOIN objects o
            ON e.object_id = o.id

        LEFT JOIN persons p1
            ON e.from_person_id = p1.id

        LEFT JOIN persons p2
            ON e.to_person_id = p2.id

        WHERE o.analysis_id = ?

        ORDER BY e.timestamp

    """, (analysis_id,))


def get_trajectories(analysis_id):

    return query("""
        SELECT
            o.track_id AS object_id,
            o.class_name AS object_class,
            t.frame,
            t.timestamp,
            t.center_x,
            t.center_y,
            t.x1,
            t.y1,
            t.x2,
            t.y2,
            t.confidence,
            p.track_id AS confirmed_holder,
            t.association_status

        FROM trajectories t

        JOIN objects o
            ON t.object_id = o.id

        LEFT JOIN persons p
            ON t.holder_person_id = p.id

        WHERE o.analysis_id = ?

        ORDER BY t.frame, o.track_id

    """, (analysis_id,))


def get_dashboard_stats():

    return query("""
        SELECT
            (
                SELECT COUNT(*)
                FROM analyses
            ) AS analyses,

            (
                SELECT COUNT(*)
                FROM persons
            ) AS known_person_tracks,

            (
                SELECT COUNT(*)
                FROM objects
            ) AS objects,

            (
                SELECT COUNT(*)
                FROM transfer_events
                WHERE event_type = 'transfer'
            ) AS transfers,

            (
                SELECT COUNT(*)
                FROM transfer_events
            ) AS events,

            (
                SELECT COUNT(*)
                FROM trajectories
            ) AS observations
    """).iloc[0].to_dict()
