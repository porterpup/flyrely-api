-- 006_beta_invites.sql : invite-only sign-up for the beta.
-- Paste into Supabase > SQL Editor > New query > Run. Safe to run twice.
-- THEN turn it on: Authentication > Hooks > Before User Created > Postgres function >
-- public.flyrely_require_invite. Until the hook is on, sign-up stays open to anyone with the URL.
--
-- Invite someone:     insert into public.beta_invites (email, note) values ('name@example.com', 'who they are');
-- Withdraw an invite: delete from public.beta_invites where email = 'name@example.com';
--                     (This stops a new account. It does not close one that already exists.)
-- Existing accounts are not affected: the hook only runs when an account is created.

create table if not exists public.beta_invites (
    email      text primary key check (email = lower(btrim(email)) and position('@' in email) > 1),
    note       text,
    invited_at timestamptz not null default now()
);

-- The list holds other people's email addresses, so the app's own roles get nothing at all.
alter table public.beta_invites enable row level security;
-- Intentionally no policies.
revoke all on public.beta_invites from anon, authenticated, public;

-- Security definer: the function can read the list without opening the table to the auth role.
create or replace function public.flyrely_require_invite(event jsonb) returns jsonb
language plpgsql stable security definer set search_path = '' as $$
begin
    if exists (select 1 from public.beta_invites
               where email = lower(btrim(event -> 'user' ->> 'email'))) then
        return '{}'::jsonb;
    end if;
    return jsonb_build_object('error', jsonb_build_object(
        'http_code', 403,
        'message', 'FlyRely beta is invite only'));
end $$;

grant usage on schema public to supabase_auth_admin;
grant execute on function public.flyrely_require_invite(jsonb) to supabase_auth_admin;
revoke execute on function public.flyrely_require_invite(jsonb) from anon, authenticated, public;
