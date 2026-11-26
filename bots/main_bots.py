from maxDamagePlayer import MaxDamagePlayer
from poke_env import AccountConfiguration # type: ignore
from poke_env.player import RandomPlayer # type: ignore
from poke_env.data import GenData # type: ignore

import asyncio

accountConfig1 = AccountConfiguration("Max Damage", None)
accountConfig2 = AccountConfiguration("Random", None)


player1 = MaxDamagePlayer(accountConfig1)
player2 = RandomPlayer(accountConfig2)

async def battle():
	await player1.battle_against(player2, n_battles=50)

	print(
		f"Player {player1.username} won {player1.n_won_battles} out of {player1.n_finished_battles} played"
	)
	print(
		f"Player {player2.username} won {player2.n_won_battles} out of {player2.n_finished_battles} played"
	)

if __name__ == "__main__":
    asyncio.run(battle())
