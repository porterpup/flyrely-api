-- beta_report.sql : how the invite-only beta is going, as totals only (no names or emails).
-- Paste into Supabase > SQL Editor > New query > Run. Read-only. Needs migrations 005 and 006.
--
-- Only people in beta_invites count, so older test accounts don't inflate the numbers. Days are US Eastern.
-- "Came back" means they added a flight on a later day than their first one. It misses people who only
-- open the app to look, so read it next to "Opened the app in the last 7 days".

with people as (
    select i.email, u.id,
           greatest(u.last_sign_in_at,
                    (select max(s.updated_at) from auth.sessions s where s.user_id = u.id)) as last_seen
    from public.beta_invites i
    left join auth.users u on lower(u.email) = i.email
),
flights as (  -- includes flights they later removed: adding one is still use
    select f.user_id, count(*) as added,
           count(distinct (f.created_at at time zone 'America/New_York')::date) as days
    from public.user_flights f
    join people p on p.id = f.user_id
    group by f.user_id
)
select step, total from (
    select 1 as n, 'Invited' as step, count(*) as total from people
    union all select 2, 'Signed up', count(*) from people where id is not null
    union all select 3, 'Tracked a flight', count(*) from flights
    union all select 4, 'Tracked 3 or more flights', count(*) from flights where added >= 3
    union all select 5, 'Came back', count(*) from flights where days >= 2
    union all select 6, 'Opened the app in the last 7 days', count(*) from people where last_seen > now() - interval '7 days'
    union all select 7, 'Flights tracked in all', coalesce(sum(added), 0)::bigint from flights
) r
order by n;
